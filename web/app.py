#!/usr/bin/env python3
"""
Flask server for LLM benchmark dashboard with SocketIO
"""

import asyncio
import gzip
import hashlib
import ipaddress
import json
import logging
import mimetypes
import os
import re
import secrets
import select
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import httpx
from flask import (
    Flask,
    Response,
    has_request_context,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)
from flask_cors import CORS
from flask_socketio import SocketIO

try:
    from flask_sockets import Sockets
except ImportError:
    Sockets = None

# Add project root to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import contextlib
import io
import tarfile
import uuid

import docker

from llm_benchmark_suite import QUICK_BENCHMARK_GROUP, QUICK_BENCHMARK_IDS, LLMModelBenchmark
from multistep_benchmark import MultiStepBenchmark
from online_providers import build_learning_record
from sandbox_exec import (
    ensure_audio_encoder,
    serve_app,
    serve_ui,
    stop_serve,
    ui_exec,
    ui_restart,
    ui_screenshot,
    ui_status,
)
from web import whats_new
from web.benchmark_jobs import BenchmarkRunStore
from web.model_tracker import model_tracker
from web.shared_llm_benchmark import SharedLLMModelBenchmark


# Load .env file if present
def load_dotenv_custom():
    base_dir = Path(__file__).resolve().parent.parent
    dotenv_path = base_dir / ".env"
    if dotenv_path.exists():
        with open(dotenv_path) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if "=" in line:
                    key, _, value = line.partition("=")
                    key = key.strip()
                    value = value.strip().strip("\"'")
                    os.environ.setdefault(key, value)


load_dotenv_custom()

DEBUG_LOGGING = os.getenv("DEBUG", "0").lower() in ("1", "true", "yes") or os.getenv("DEBUG_LOGGING", "0").lower() in (
    "1",
    "true",
    "yes",
)
if not DEBUG_LOGGING:
    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)

app = Flask(__name__)
CORS(app)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY") or secrets.token_hex(32)
if Sockets is not None:
    sockets = Sockets(app)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

whats_new.register(app)


@app.after_request
def add_cache_headers(response):
    """Prevent caching of static JS/CSS and API endpoints to avoid stale data/code."""
    if (
        (request.path.startswith("/static/") and request.path.endswith((".js", ".css")))
        or request.path.startswith("/api/")
        or request.path.startswith("/ui/launcher/")
    ):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
    return response


@app.after_request
def gzip_request_monitor(response):
    """Compress the Request Monitor's JSON when the client accepts gzip.

    Prompts compress roughly ten to one, which is most of what a phone downloads on the first
    page. Scoped to /api/requests so no other route's behaviour changes.
    """
    if not request.path.startswith("/api/requests"):
        return response
    if response.direct_passthrough or response.status_code != 200:
        return response
    if response.headers.get("Content-Encoding"):
        return response
    if "gzip" not in (request.headers.get("Accept-Encoding") or "").lower():
        return response
    data = response.get_data()
    if len(data) < 500:
        return response
    response.set_data(gzip.compress(data, compresslevel=6))
    response.headers["Content-Encoding"] = "gzip"
    response.headers["Content-Length"] = str(len(response.get_data()))
    response.headers.add("Vary", "Accept-Encoding")
    return response


benchmark = LLMModelBenchmark()
shared_llm_benchmark = SharedLLMModelBenchmark()
multistep_benchmark = MultiStepBenchmark()
benchmark_runs = BenchmarkRunStore()

puller_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "alpaca-puller.py")
PROXY_URL = os.environ.get("PROXY_URL", "http://host.docker.internal:11434")
LLAMA_SERVER_URL = os.environ.get("LLAMA_SERVER_URL", "http://llama-server:8080")
AUDIO_SERVER_URL = os.environ.get("AUDIO_SERVER_URL", "http://audio-server:8082")


LOCAL_SUBNETS = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("100.64.0.0/10"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("fe80::/10"),
    ipaddress.ip_network("fc00::/7"),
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


def get_flask_client_ip(req) -> str:
    """Extract client IP from Flask request considering forward headers."""
    xff = req.headers.get("x-forwarded-for", "").strip()
    if xff:
        parts = [ip.strip() for ip in xff.split(",")]
        if parts and parts[0]:
            return parts[0]
    x_real = req.headers.get("x-real-ip", "").strip()
    if x_real:
        return x_real
    if req.remote_addr:
        return req.remote_addr.strip()
    return ""


def is_flask_client_local(req) -> bool:
    """Check if the requesting client is from a local LAN / Docker subnet."""
    raw_ip = get_flask_client_ip(req)
    if not raw_ip or raw_ip == "unknown-ip":
        return False
    raw_clean = raw_ip.strip().lower()
    if raw_clean in LOCAL_HOSTNAMES:
        return True
    if raw_clean.startswith("::ffff:"):
        raw_clean = raw_clean[7:]
    if "%" in raw_clean:
        raw_clean = raw_clean.split("%")[0]
    try:
        ip_obj = ipaddress.ip_address(raw_clean)
        if ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_link_local:
            return True
        return any(ip_obj in subnet for subnet in LOCAL_SUBNETS)
    except ValueError:
        return False


def is_flask_request_authenticated(req) -> bool:
    """Check if request is authorized via local bypass, session, or API key."""
    # Local LAN clients (192.168.0.0, 10.0.0.0, 172.16-31, loopback, docker) bypass auth
    if is_flask_client_local(req):
        return True

    expected = os.environ.get("ALPACA_API_KEY", "").strip() or os.environ.get("ADMIN_PASSWORD", "").strip()
    public_mode = os.environ.get("ALPACA_PUBLIC_MODE", "").strip().lower() in ("1", "true", "yes")

    # If no key/password configured, allow external access ONLY if explicitly opted-in via ALPACA_PUBLIC_MODE=1
    if not expected:
        return public_mode

    if session.get("authenticated") is True:
        return True
    auth = req.headers.get("authorization", "").strip()
    if auth:
        token = auth[7:].strip() if auth.lower().startswith("bearer ") else auth
        if token == expected:
            return True
    x_key = (req.headers.get("x-api-key") or req.headers.get("x-api-token") or "").strip()
    return x_key == expected


#: Third-party code the dashboard used to pull from a CDN at render time. It is
#: vendored under web/static/vendor/ so that first paint does not depend on
#: someone else's uptime - measured at 3516 ms with the CDN and 760 ms without.
#:
#: These are checked at startup and the process refuses to come up without them.
#: A 404 for chart.js would not be an obvious failure: the page would render,
#: the nav would work, and only the charts would be silently absent, which is
#: worse than not starting. Naming the missing file is the whole point.
VENDOR_DIR = Path(__file__).resolve().parent / "static" / "vendor"
REQUIRED_VENDOR_FILES = (
    "chart.umd.min.js",  # Chart.js 4.5.1 - pinned; the bare npm URL tracked latest
    "socket.io.min.js",  # socket.io 4.7.5 - must match the flask-socketio server
    "fonts/Inter-latin.woff2",
    "fonts/Inter-latin-ext.woff2",
    "fonts/JetBrainsMono-latin.woff2",
    "fonts/JetBrainsMono-latin-ext.woff2",
)


# python:3.11-slim ships a mimetypes database that does not know woff2, so
# Flask served the vendored fonts as application/octet-stream - correct enough
# for a browser that honours the `format('woff2')` hint in the @font-face rule,
# and wrong for anything that trusts the Content-Type. Registered here rather
# than left to the base image, because the same checkout serves the right type
# on a newer Python and the wrong one in the container.
for _ext, _type in (
    (".woff2", "font/woff2"),
    (".woff", "font/woff"),
    (".ttf", "font/ttf"),
    (".otf", "font/otf"),
):
    mimetypes.add_type(_type, _ext)


def _verify_vendor_assets() -> None:
    missing = [name for name in REQUIRED_VENDOR_FILES if not (VENDOR_DIR / name).is_file()]
    if missing:
        raise RuntimeError(
            f"alpaca-web cannot start: {len(missing)} vendored front-end asset(s) missing from "
            f"{VENDOR_DIR}: {', '.join(missing)}. They are tracked in git under "
            f"web/static/vendor/; a partial checkout or a bad deploy is the usual cause. "
            f"Restoring them is the fix - there is no CDN fallback by design."
        )


_verify_vendor_assets()


@app.before_request
def enforce_auth_middleware():
    """Redirect unauthenticated public browser requests to /login and return 401 for API calls."""
    if request.path.startswith("/static/") or request.path in (
        "/login",
        "/logout",
        "/api/auth/status",
        "/health",
        "/favicon.ico",
    ):
        return None

    if is_flask_request_authenticated(request):
        return None

    if request.path.startswith("/api/"):
        return jsonify({"error": "Unauthorized. Please authenticate."}), 401

    return redirect(url_for("login_view"))


def get_proxy_headers(extra_headers: dict[str, str] | None = None) -> dict[str, str]:
    headers = dict(extra_headers or {})
    # A job or tool that says it can wait is also background work for the model behind this page.
    if has_request_context() and request.headers.get("X-Priority"):
        headers.setdefault("X-Priority", request.headers["X-Priority"])
    # Lets the page stop what it asked for (see /api/stop).
    if has_request_context() and request.headers.get("X-Stop-Name"):
        headers.setdefault("X-Stop-Name", request.headers["X-Stop-Name"])
    key = os.environ.get("ALPACA_API_KEY", "").strip()
    if key:
        headers.setdefault("Authorization", f"Bearer {key}")
        headers.setdefault("X-API-Key", key)
    return headers


def _find_proxy_url() -> str | None:
    """Return the first reachable proxy URL from PROXY_SERVER_URLS, or None."""
    import httpx

    for url in benchmark.PROXY_SERVER_URLS:
        try:
            with httpx.Client(timeout=1.0) as client:
                resp = client.get(f"{url}/api/version")
                if resp.status_code == 200:
                    return url
        except Exception:
            continue
    return None


def _breeze_tts_available() -> bool:
    """Can Podcast Studio render with Breeze TTS 2 right now?

    Breeze (talk_voices.py) lives on the audio-server, but a conversation is
    asked for through the proxy's ``/v1/audio/talk``, which clears both GPU
    cards of language models first so the engine can load. So both have to be
    up: the audio-server must answer its health endpoint with a real health
    body (``status == "ok"``, not merely a 200 from some other route), and a
    proxy must be reachable to front the talk call. Returns False on any
    error, so a render falls back to Kokoro instead of failing.
    """
    import httpx

    try:
        with httpx.Client(timeout=2.0) as client:
            resp = client.get(f"{AUDIO_SERVER_URL}/health")
            if resp.status_code != 200:
                return False
            body = resp.json()
        if not isinstance(body, dict) or body.get("status") != "ok":
            return False
    except Exception:
        return False
    return _find_proxy_url() is not None


#: Breeze TTS 2 order limits, as talk_voices.py enforces them (MAX_LINES,
#: MAX_CHARS). The web container does not carry talk_voices.py, so the panel
#: is told the same numbers the podcast status reports; the engine remains
#: the one that rejects an order over them.
BREEZE_ORDER_MAX_LINES = 200
BREEZE_ORDER_MAX_CHARS = 900


def _breeze_availability(body: Any) -> dict[str, Any]:
    """Breeze TTS 2 availability for an audio-server health body already fetched.

    Same bar as ``_breeze_tts_available()`` - a real health body and a
    reachable proxy - but without fetching the health a second time, so the
    Audio Studio status poll costs one health call plus at most one proxy
    probe. ``via`` names the proxy endpoint a conversation goes through.
    """
    out: dict[str, Any] = {
        "online": False,
        "engine": "breeze-tts-2",
        "via": None,
        "max_lines": BREEZE_ORDER_MAX_LINES,
        "max_chars": BREEZE_ORDER_MAX_CHARS,
        "reason": "the audio-server and the proxy must both be reachable",
    }
    if not isinstance(body, dict) or body.get("status") != "ok":
        return out
    proxy = _find_proxy_url()
    if proxy is None:
        return out
    out["online"] = True
    out["via"] = f"{proxy}/v1/audio/talk"
    out["reason"] = None
    return out


active_pulls: dict[str, dict[str, Any]] = {}
active_pulls_lock = threading.Lock()


def _terminate_process(process, model_name):
    """Terminate a subprocess with SIGTERM, retry with SIGKILL on timeout."""
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            print(f"Warning: could not kill process for {model_name}")


def run_puller_thread(model_name, source, local_name, no_resume=False, companion=False):
    global active_pulls

    cmd = [sys.executable, puller_path, "pull", model_name]
    if source and source != "auto":
        cmd += ["--source", source]
    if local_name:
        cmd += ["--name", local_name]
    if no_resume:
        cmd += ["--no-resume"]
    if companion:
        cmd += ["--companion"]

    process = None
    try:
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        # Explicitly pass ROUTER_MODELS_DIR so puller checks the same stop directory
        router_dir = os.getenv("ROUTER_MODELS_DIR")
        if router_dir:
            env["ROUTER_MODELS_DIR"] = router_dir

        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )

        assert process.stdout is not None, "subprocess stdout should not be None with stdout=PIPE"

        print(f"Pull started: {model_name} (PID: {process.pid})")
        socketio.emit("pull_log", {"model": model_name, "line": f"[alpaca] Pull started (PID: {process.pid})"})

        while True:
            # Use select() with 1s timeout instead of blocking readline() forever
            ready, _, _ = select.select([process.stdout], [], [], 1.0)
            if ready:
                line = process.stdout.readline()
                if not line and process.poll() is not None:
                    break
                if line:
                    line_str = line.rstrip()
                    with active_pulls_lock:
                        if model_name in active_pulls:
                            active_pulls[model_name]["logs"].append(line_str)
                            if len(active_pulls[model_name]["logs"]) > 1000:
                                active_pulls[model_name]["logs"].pop(0)
                    socketio.emit("pull_log", {"model": model_name, "line": line_str})
            else:
                # Timeout from select() - check for stop/cancel
                pass

            # Check for stop/cancel events on every loop iteration
            with active_pulls_lock:
                if model_name not in active_pulls:
                    break
                status = active_pulls[model_name].get("status", "running")
                if status == "cancelled":
                    print(f"Pull cancelled: {model_name}")
                    _terminate_process(process, model_name)
                    socketio.emit("pull_status", {"model": model_name, "status": "cancelled"})
                    return
                elif status == "stopping":
                    active_pulls[model_name]["status"] = "stopping"
                    print(f"Pull stopping: {model_name}")
                    _terminate_process(process, model_name)
                    active_pulls[model_name]["status"] = "stopped"
                    socketio.emit("pull_status", {"model": model_name, "status": "stopped"})
                    stop_dir = Path(router_dir or os.getenv("ROUTER_MODELS_DIR", ".alpaca-router")) / ".alpaca-stop"
                    (stop_dir / re.sub(r"[/:.]", "_", model_name)).unlink(missing_ok=True)
                    (stop_dir / model_name.replace("/", "_").replace(":", "_")).unlink(missing_ok=True)
                    return

        rc = process.poll()
        with active_pulls_lock:
            if model_name in active_pulls:
                status = active_pulls[model_name].get("status", "running")
                if status == "stopping":
                    active_pulls[model_name]["status"] = "stopped"
                    socketio.emit("pull_status", {"model": model_name, "status": "stopped"})
                    stop_dir = Path(router_dir or os.getenv("ROUTER_MODELS_DIR", ".alpaca-router")) / ".alpaca-stop"
                    stop_file = stop_dir / f"{model_name.replace('/', '_').replace(':', '_')}"
                    stop_file.unlink(missing_ok=True)
                    return

        if rc == 0:
            model_tracker.record_model_seen(model_name, source="local")
            socketio.emit("pull_status", {"model": model_name, "status": "success"})
        else:
            # Clean up stop marker on failure so it doesn't block future pulls
            stop_dir = Path(router_dir or os.getenv("ROUTER_MODELS_DIR", ".alpaca-router")) / ".alpaca-stop"
            stop_file = stop_dir / f"{model_name.replace('/', '_').replace(':', '_')}"
            stop_file.unlink(missing_ok=True)
            socketio.emit(
                "pull_status",
                {"model": model_name, "status": "failed", "error": f"Exit code {rc}"},
            )

    except Exception as e:
        if process is not None and process.poll() is None:
            _terminate_process(process, model_name)
        socketio.emit("pull_status", {"model": model_name, "status": "failed", "error": str(e)})
    finally:
        with active_pulls_lock:
            active_pulls.pop(model_name, None)


# Active run status tracking
active_run: dict[str, Any] = {
    "status": "idle",  # "idle", "running", "cancelled", "completed", "failed"
    "type": None,  # "general" or "shared_llm"
    "current_model": None,
    "current_test": None,
    "current_category": None,
    "tests_completed": 0,
    "total_tests": 0,
    "models": [],
    "use_proxy": True,
    "results": [],
    "test_results": [],
    "start_time": None,
    "saved_as": None,
    "run_id": None,
    "error": None,
}

active_run_lock = threading.Lock()
cancel_event = None
benchmark_thread = None

# Enqueue/cancel serialisation for the out-of-process runner.  The worker owns
# execution; this lock only prevents two HTTP requests from enqueueing at once.
_benchmark_enqueue_lock = threading.Lock()
_benchmark_bridge_lock = threading.Lock()
_benchmark_bridge_started = False


def _use_external_runner() -> bool:
    """Whether benchmark execution belongs to the separate runner container.

    ``BENCHMARK_RUNNER_MODE=thread`` is the rollback path; the default is the
    external worker so a web restart can never abort a run.
    """
    value = os.getenv("BENCHMARK_RUNNER_MODE", "external").strip().lower()
    return value not in ("0", "false", "no", "thread", "inprocess", "in-process")


def _external_run_active() -> bool:
    return _use_external_runner() and benchmark_runs.has_pending_or_running()


def _kill_benchmark_runner_container() -> bool:
    """Force-kill the worker container; Docker restarts it for the next job."""
    try:
        client = docker.from_env()
        container = client.containers.get(
            os.getenv("BENCHMARK_RUNNER_CONTAINER", "benchmark-runner")
        )
        container.kill()
        return True
    except Exception as exc:
        print(f"[benchmark] could not kill benchmark-runner container: {exc}")
        return False


def _kill_inprocess_benchmark():
    """Force-kill the in-process (thread) benchmark run.

    A thread cannot be killed outright, so the run's cancel event stops the
    benchmark at its next test/model boundary, and the run is marked killed.
    There is no worker container to kill in this mode.
    """
    with active_run_lock:
        if active_run["status"] != "running":
            return jsonify({"error": "No active benchmark is running"}), 400
        run_id = active_run.get("run_id")
        if cancel_event is not None:
            cancel_event.set()
        active_run.update(
            {
                "status": "killed",
                "error": "Killed by user",
                "current_model": None,
                "current_test": None,
                "current_category": None,
            }
        )
    socketio.emit("benchmark_cancelled", {"message": "Benchmark killed by user"})
    return jsonify({"status": "killed", "run_id": run_id, "container_killed": False})


def _hydrate_external_run() -> None:
    """Load durable runner status into ``active_run`` after a web restart."""
    if not _use_external_runner():
        return
    ext = benchmark_runs.read_active()
    if not ext:
        return
    with active_run_lock:
        # Never clobber a live legacy in-process run.
        if active_run.get("status") == "running" and not active_run.get("run_id"):
            return
        benchmark_runs.hydrate_active_run(active_run)


def start_benchmark_event_bridge() -> None:
    """Tail the runner's event log and feed the existing SocketIO callback."""
    global _benchmark_bridge_started
    if not _use_external_runner():
        return
    with _benchmark_bridge_lock:
        if _benchmark_bridge_started:
            return
        _benchmark_bridge_started = True
    threading.Thread(
        target=_benchmark_event_bridge,
        name="benchmark-event-bridge",
        daemon=True,
    ).start()


def _benchmark_event_bridge() -> None:
    """Relay runner events into the same progress callback used in-process.

    A freshly enqueued run is read from offset 0 so the UI receives
    ``benchmark_start``.  When attaching to a run already in progress (e.g. the
    web process restarted), the log is read from its current end and
    ``active_run`` is hydrated from ``active.json`` instead.
    """
    current_run_id: str | None = None
    current_callback = None
    offset = 0
    while True:
        try:
            ext = benchmark_runs.read_active()
            run_id = str(ext.get("run_id")) if ext and ext.get("run_id") else None
            if ext and run_id:
                if run_id != current_run_id:
                    current_run_id = run_id
                    current_callback = get_progress_callback(ext.get("type") or "shared_llm")
                    event_path = benchmark_runs.events_dir / f"{run_id}.jsonl"
                    if int(ext.get("tests_completed") or 0) == 0 and ext.get("status") == "running":
                        offset = 0
                    else:
                        offset = event_path.stat().st_size if event_path.exists() else 0
                    _hydrate_external_run()
                events, offset = benchmark_runs.read_events(run_id, offset)
                for record in events:
                    event = record.get("event")
                    data = record.get("data") or {}
                    if event and current_callback:
                        try:
                            current_callback(event, data)
                        except Exception as exc:
                            print(f"[benchmark-bridge] callback {event} failed: {exc}")
            else:
                current_run_id = None
                current_callback = None
                offset = 0
        except Exception as exc:
            print(f"[benchmark-bridge] {exc}")
        time.sleep(1.0)

# Per-run scratch that is only meaningful while the run is still going. Both grow
# one entry per model / per test, and every result record carries the model's
# whole response -- which for a UI test includes a base64 PNG screenshot. A full
# general-suite corpus is tens of megabytes. It is not small by accident: the
# dashboard reads it from GET /api/status *while a run is live* to animate the
# charts, so during a run it is genuinely wanted. Retaining it afterwards is not:
# both GET /api/status and the SocketIO "sync_status" emitted on every connect
# serialise this whole dict, so a retained corpus is re-sent on every poll
# indefinitely for data that is already written to `saved_as` and served by
# /api/results.
_RUN_SCRATCH_KEYS = ("results", "test_results")


_benchmark_signal_lock = threading.Lock()
_benchmark_signal_seq = 0


def _proxy_benchmark_active(active: bool, models=None, run_id=None) -> None:
    """Tell the proxy a benchmark owns the card so it can protect the run.

    Best-effort and fire-and-forget: a proxy that is down or an older build without
    the endpoint must never break the benchmark itself. Serialised with a sequence
    number so an earlier ``active=True`` post can never overtake a later ``active=False``.
    """
    global _benchmark_signal_seq
    payload: dict[str, Any] = {"active": bool(active)}
    if models:
        payload["model"] = models[0] if isinstance(models, (list, tuple)) and models else models
    if run_id:
        payload["run_id"] = run_id

    with _benchmark_signal_lock:
        _benchmark_signal_seq += 1
        my_seq = _benchmark_signal_seq

    def _post() -> None:
        with _benchmark_signal_lock:
            if my_seq < _benchmark_signal_seq:
                return
            try:
                with httpx.Client(timeout=3.0) as client:
                    client.post(
                        f"{PROXY_URL}/admin/benchmark/active",
                        json=payload,
                        headers=get_proxy_headers(),
                    )
            except Exception as exc:  # never fail a benchmark on this
                print(f"[benchmark] could not signal proxy exclusive mode: {exc}")

    threading.Thread(target=_post, daemon=True).start()


def _finish_active_run(status: str, saved_as: str | None = None) -> None:
    """Move ``active_run`` to a terminal state and release the run's scratch data.

    Call this with ``active_run_lock`` already held. The result corpus is dropped
    rather than left in place -- see ``_RUN_SCRATCH_KEYS``. The Results tab loads
    from /api/results, so nothing downstream needs it once the run is over.
    """
    active_run["status"] = status
    active_run["current_model"] = None
    active_run["current_test"] = None
    active_run["current_category"] = None
    if saved_as is not None:
        active_run["saved_as"] = saved_as
    for key in _RUN_SCRATCH_KEYS:
        active_run[key] = []
    _proxy_benchmark_active(False)


# Callback for progress reporting from inside the benchmark threads
def get_progress_callback(run_type):
    # Multi-step runs report one event per conversation turn; track cumulative
    # turn counts so the progress bar can move within a long workflow.
    ms_state = {"wf": None, "done": 0, "cur_total": 0}

    def callback(event, data):
        global active_run
        with active_run_lock:
            if event == "benchmark_start":
                ms_state.update({"wf": None, "done": 0, "cur_total": 0})
                active_run["status"] = "running"
                active_run["type"] = run_type
                active_run["models"] = data["models"]
                active_run["use_proxy"] = data["use_proxy"]
                active_run["total_tests"] = data["total_tests"]
                active_run["tests_completed"] = 0
                active_run["results"] = []
                active_run["test_results"] = []
                active_run["start_time"] = data["timestamp"]
                active_run["saved_as"] = None
                _proxy_benchmark_active(True, models=data.get("models"))

                socketio.emit(
                    "benchmark_start",
                    {
                        "type": run_type,
                        "models": data["models"],
                        "total_models": len(data.get("models", [])),
                        "use_proxy": data["use_proxy"],
                        "total_tests": data["total_tests"],
                        "timestamp": data["timestamp"],
                    },
                )

            elif event == "model_start":
                active_run["current_model"] = data["model"]
                socketio.emit("model_start", {"model": data["model"]})

            elif event == "test_start":
                active_run["current_test"] = data["test_label"]
                active_run["current_category"] = data["category"]
                socketio.emit(
                    "test_start",
                    {
                        "model": data["model"],
                        "category": data["category"],
                        "test_id": data["test_id"],
                        "test_label": data["test_label"],
                    },
                )

            elif event == "test_step":
                # Multi-step workflows emit one event per agentic turn so the
                # dashboard shows movement during long conversations.
                step_no = data.get("step")
                total = data.get("total")
                label = f"{data.get('workflow_label') or data.get('workflow')} - turn {step_no}/{total}: {data.get('label')}"
                active_run["current_test"] = label
                socketio.emit(
                    "test_start",
                    {
                        "model": data["model"],
                        "category": data.get("category"),
                        "test_id": data.get("workflow"),
                        "test_label": label,
                    },
                )
                budget = data.get("num_predict")
                msg = f"↻ turn {step_no}/{total}: {data.get('label')}"
                if budget:
                    msg += f" (budget {budget} tokens)"
                socketio.emit("benchmark_step", {"model": data["model"], "message": msg})

                # Turn-level progress: each agentic turn counts as one unit so
                # the dashboard bar advances during long multi-turn workflows.
                try:
                    step_i, total_i = int(step_no), int(total)
                except (TypeError, ValueError):
                    step_i = total_i = 0
                wf_key = f"{data.get('model')}::{data.get('workflow')}"
                if ms_state["wf"] != wf_key:
                    ms_state["done"] += ms_state["cur_total"]
                    ms_state["cur_total"] = total_i
                    ms_state["wf"] = wf_key
                elif run_type == "multistep" and total_i > ms_state["cur_total"]:
                    ms_state["cur_total"] = total_i
                active_run["tests_completed"] = ms_state["done"] + max(0, step_i - 1)
                if ms_state["done"] + ms_state["cur_total"]:
                    active_run["total_tests"] = ms_state["done"] + ms_state["cur_total"]
                socketio.emit("sync_status", dict(active_run))

            elif event == "test_complete":
                active_run["tests_completed"] += 1
                result = data.get("result") or {}
                if not isinstance(result, dict):
                    result = {}
                error = result.get("error") or result.get("code_error") or ""
                active_run.setdefault("test_results", []).append(
                    {
                        "model": data.get("model"),
                        "test_id": data.get("test_id"),
                        "test_label": data.get("test_label"),
                        "category": data.get("category"),
                        "success": result.get("success"),
                        "score": result.get("score"),
                        "functional_pass": result.get("functional_pass"),
                        "code_ran": result.get("code_ran"),
                        "lint_passed": result.get("lint_passed"),
                        "failure_kind": result.get("failure_kind"),
                        "error": str(error)[:500],
                        "latency": result.get("latency"),
                        "tokens_generated": result.get("tokens_generated"),
                        "requested_num_predict": result.get("requested_num_predict"),
                        "num_predict": result.get("num_predict"),
                        "finish_reason": result.get("finish_reason"),
                        "retry_count": result.get("retry_count"),
                        "continuation_count": result.get("continuation_count"),
                        "repair_tokens_generated": result.get("repair_tokens_generated"),
                        "repair_latency": result.get("repair_latency"),
                        "repair_wall_latency": result.get("repair_wall_latency"),
                        "repaired": result.get("repaired"),
                        "repair_failed_note": result.get("repair_failed_note"),
                    }
                )
                socketio.emit(
                    "test_complete",
                    {
                        "model": data["model"],
                        "category": data["category"],
                        "test_id": data["test_id"],
                        "test_label": data["test_label"],
                        "result": data["result"],
                        "progress": {
                            "completed": active_run["tests_completed"],
                            "total": active_run["total_tests"],
                            "percentage": round((active_run["tests_completed"] / active_run["total_tests"]) * 100),
                        },
                    },
                )

            elif event == "model_complete":
                active_run["results"].append(data["results"])
                try:
                    m_name = data.get("model")
                    res_obj = data.get("results", {})
                    tasks = (
                        res_obj.get("tasks", [])
                        if isinstance(res_obj, dict)
                        else (res_obj.get("tests", []) if isinstance(res_obj, dict) else [])
                    )
                    tot = len(tasks)
                    succ = sum(1 for t in tasks if isinstance(t, dict) and t.get("success"))
                    pct = (succ / tot * 100.0) if tot > 0 else 0.0
                    model_tracker.record_benchmark_result(
                        model_id=m_name,
                        score_pct=pct,
                        run_type=run_type,
                        result_file=active_run.get("saved_as") or "",
                    )
                except Exception:
                    pass
                socketio.emit("model_complete", {"model": data["model"], "results": data["results"]})

            elif event == "benchmark_complete":
                saved_path = data.get("saved_as") or ""
                _finish_active_run(data.get("status", "completed"), saved_path)
                try:
                    for res_item in data.get("results", []):
                        if isinstance(res_item, dict) and res_item.get("model"):
                            m_name = res_item.get("model")
                            tasks = res_item.get("tasks") or res_item.get("tests") or []
                            tot = len(tasks)
                            succ = sum(1 for t in tasks if isinstance(t, dict) and t.get("success"))
                            pct = (succ / tot * 100.0) if tot > 0 else 0.0
                            model_tracker.record_benchmark_result(
                                model_id=m_name,
                                score_pct=pct,
                                run_type=run_type,
                                result_file=saved_path,
                            )
                except Exception:
                    pass
                socketio.emit("benchmark_complete", data)

            elif event == "benchmark_cancelled":
                _finish_active_run("cancelled")
                socketio.emit("benchmark_cancelled", {"message": "Benchmark cancelled by user"})

    return callback


def run_general_in_thread(
    models, use_proxy, run_cancel_event, callback, test_ids=None, resume=False, groups=None, tiers=None
):
    global active_run
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    async def run():
        try:
            await benchmark.run_model_benchmarks(
                models=models,
                use_proxy=use_proxy,
                progress_callback=callback,
                cancel_event=run_cancel_event,
                test_ids=test_ids,
                resume=resume,
                groups=groups,
                tiers=tiers,
            )
        except Exception as e:
            print(f"Error in benchmark execution: {e}")
            socketio.emit("benchmark_error", {"error": str(e)})
            with active_run_lock:
                _finish_active_run("failed")
        finally:
            # Guarantee we never stay stuck in "running" state
            with active_run_lock:
                if active_run["status"] == "running":
                    print("[benchmark] Thread exiting with status still 'running' - forcing to 'completed'")
                    _finish_active_run("completed")
                    socketio.emit(
                        "benchmark_complete",
                        {"status": "completed", "saved_as": active_run.get("saved_as")},
                    )

    loop.run_until_complete(run())
    loop.close()


def run_shared_llm_in_thread(
    models, use_proxy, run_cancel_event, callback, task_ids=None, custom_keys=None, repeats: int = 1
):
    global active_run
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    async def run():
        try:
            await shared_llm_benchmark.run_shared_llm_benchmarks(
                models=models,
                use_proxy=use_proxy,
                progress_callback=callback,
                cancel_event=run_cancel_event,
                task_ids=task_ids,
                custom_keys=custom_keys,
                repeats=repeats,
            )
        except Exception as e:
            print(f"Error in SharedLLM execution: {e}")
            socketio.emit("benchmark_error", {"error": str(e)})
            with active_run_lock:
                _finish_active_run("failed")
        finally:
            # Guarantee we never stay stuck in "running" state
            with active_run_lock:
                if active_run["status"] == "running":
                    print("[benchmark] SharedLLM thread exiting with status still 'running' - forcing to 'completed'")
                    _finish_active_run("completed")
                    socketio.emit(
                        "benchmark_complete",
                        {"status": "completed", "saved_as": active_run.get("saved_as")},
                    )

    loop.run_until_complete(run())
    loop.close()


def run_multistep_in_thread(models, use_proxy, run_cancel_event, callback, workflow_ids=None, custom_keys=None):
    global active_run
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    async def run():
        try:
            await multistep_benchmark.run_multistep_benchmarks(
                models=models,
                use_proxy=use_proxy,
                progress_callback=callback,
                cancel_event=run_cancel_event,
                workflow_ids=workflow_ids,
                custom_keys=custom_keys,
            )
        except Exception as e:
            print(f"Error in MultiStep execution: {e}")
            socketio.emit("benchmark_error", {"error": str(e)})
            with active_run_lock:
                _finish_active_run("failed")
        finally:
            # Guarantee we never stay stuck in "running" state
            with active_run_lock:
                if active_run["status"] == "running":
                    print("[benchmark] MultiStep thread exiting with status still 'running' - forcing to 'completed'")
                    _finish_active_run("completed")
                    socketio.emit(
                        "benchmark_complete",
                        {"status": "completed", "saved_as": active_run.get("saved_as")},
                    )

    loop.run_until_complete(run())
    loop.close()


# Auth Routes
@app.route("/login", methods=["GET", "POST"])
def login_view():
    """Render login page or authenticate submitted credentials."""
    if request.method == "GET":
        if is_flask_request_authenticated(request):
            return redirect(url_for("index"))
        return render_template("login.html")

    data = request.get_json(silent=True) or request.form
    submitted_key = (data.get("api_key") or data.get("password") or "").strip()
    expected = os.environ.get("ALPACA_API_KEY", "").strip() or os.environ.get("ADMIN_PASSWORD", "").strip()

    if not expected or submitted_key == expected:
        session["authenticated"] = True
        if request.is_json:
            return jsonify({"success": True, "redirect": "/"})
        return redirect(url_for("index"))

    if request.is_json:
        return jsonify({"success": False, "error": "Invalid API key or password."}), 401
    return render_template("login.html", error="Invalid API key or password."), 401


@app.route("/logout")
def logout_view():
    """Clear session and redirect to login page."""
    session.pop("authenticated", None)
    return redirect(url_for("login_view"))


@app.route("/api/auth/status")
def auth_status_api():
    """Return origin type and authentication state."""
    expected = os.environ.get("ALPACA_API_KEY", "").strip() or os.environ.get("ADMIN_PASSWORD", "").strip()
    is_local = is_flask_client_local(request)
    authenticated = is_flask_request_authenticated(request)
    return jsonify(
        {
            "authenticated": authenticated,
            "is_local": is_local,
            "auth_required": bool(expected),
            "client_ip": get_flask_client_ip(request),
        }
    )


# Routes
@app.route("/")
def index():
    """Serve the dashboard HTML"""
    return render_template("index.html")


@app.route("/curator")
def curator_tab():
    """The review pages link back here: the Curator tab of the dashboard."""
    return redirect("/#curator")


@app.route("/curator/review/<job_id>")
def curator_review_page(job_id: str):
    """Serve the standalone curator review page for a specific job."""
    return render_template("curator_review.html")


@app.route("/curator/reviews")
def curator_reviews_list():
    """Serve the standalone curator reviews list page."""
    return render_template("curator_review.html")


@app.route("/ui/launcher/<container_id>")
def ui_launcher_page(container_id: str):
    """Full-page launcher for a running UI sandbox container (opened by ⛶ Expand)."""
    st = ui_status(container_id)
    if st.get("error"):
        return f"UI container not found: {container_id}", 404
    host_port = st.get("host_port") or ""
    return render_template("ui_launcher.html", container_id=container_id, host_port=host_port)


@app.route("/api/status")
def get_status():
    """Return the current active benchmark status"""
    _hydrate_external_run()
    with active_run_lock:
        return jsonify(dict(active_run))


def _canonical_model_name(name: str) -> str:
    """Drop the ':latest' tag so the same model isn't listed twice under both
    its bare id (e.g. 'kwaipilot-...-iq4-nl') and its ':latest' form. The proxy's
    router resolution treats both forms identically, so the bare id is canonical.
    """
    return name[:-7] if name.endswith(":latest") else name


@app.route("/api/models")
def get_models():
    """Return available models from proxies and direct ollama instances.
    Includes router GGUF models (standalone files without Ollama manifests)
    by merging with _get_router_text_models(), matching the approach used
    by /api/models/text and /api/models/vision.
    """
    try:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        direct_models = loop.run_until_complete(benchmark.discover_all_models())
        proxy_models = loop.run_until_complete(benchmark.discover_all_proxy_models())
        loop.close()

        # Filter out fallback placeholder models if we successfully retrieved real proxy models
        try:
            fallback = benchmark._get_fallback_models()
        except RuntimeError:
            fallback = []
        if proxy_models and proxy_models != fallback and direct_models == fallback:
            direct_models = []

        router_models = _get_router_text_models()

        # Normalize + dedupe: router/GGUF and proxy-discovered sources can expose
        # the same model under two id forms (bare vs ':latest'); keep the canonical
        # (bare) form so the dashboard Target Models list shows each model once.
        seen: set[str] = set()
        combined: list[str] = []
        for name in direct_models + proxy_models + router_models:
            canonical = _canonical_model_name(name)
            if canonical not in seen:
                seen.add(canonical)
                combined.append(canonical)
        return jsonify({"models": combined, "direct_models": direct_models, "proxy_models": proxy_models})
    except Exception as e:
        # No silent fallback to hardcoded model ids: report the true (empty) state.
        return jsonify(
            {
                "models": [],
                "direct_models": [],
                "proxy_models": [],
                "warning": str(e),
            }
        )


FUNCTIONAL_GRADER_VERSIONS = LLMModelBenchmark.FUNCTIONAL_GRADER_VERSIONS
OBJECTIVE_GRADER_VERSION = LLMModelBenchmark.OBJECTIVE_GRADER_VERSION


def _compute_test_hash(test_dict):
    """Compute deterministic SHA-256 hash for a test definition."""
    if not isinstance(test_dict, dict):
        return ""
    atts = [a.get("name", "") for a in test_dict.get("attachments", []) if isinstance(a, dict)]
    is_code_test = test_dict.get("type") in ("code", "ui") or test_dict.get("category") in (
        LLMModelBenchmark.CODE_CATEGORIES
    )
    canonical = {
        "id": test_dict.get("id", ""),
        "prompt": (test_dict.get("prompt") or "").strip(),
        "expected": str(test_dict.get("expected") or "").strip(),
        "expected_output": str(test_dict.get("expected_output") or "").strip(),
        "type": test_dict.get("type", "functional"),
        "kind": test_dict.get("kind", "text"),
        "attachments": sorted(atts),
    }
    if is_code_test:
        canonical["grader_directive"] = LLMModelBenchmark.GRADER_DIRECTIVE_VERSION
        canonical["code_grader"] = LLMModelBenchmark.CODE_GRADER_VERSION
    grader_version = FUNCTIONAL_GRADER_VERSIONS.get(test_dict.get("id"))
    if grader_version:
        canonical["functional_grader"] = grader_version
    if canonical["expected"]:
        canonical["objective_grader"] = OBJECTIVE_GRADER_VERSION
    if test_dict.get("review_only"):
        canonical["review_only"] = True
    dumped = json.dumps(canonical, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(dumped.encode("utf-8")).hexdigest()[:12]


def _get_test_benchmark_stats():
    """Scan all model benchmark records and aggregate test run history and currency."""
    stats: dict[str, dict] = {}

    current_tests: dict[str, dict] = {}
    for _cat, t in _iter_all_tests():
        tid = t.get("id")
        if tid:
            current_tests[tid] = t

    def _record_run(data, model_name, run):
        """Aggregate a single run's category blocks into the stats table."""
        if not isinstance(run, dict):
            return
        for cat_key, cat_val in run.items():
            if not isinstance(cat_val, dict) or not cat_key.startswith("category_"):
                continue
            for t in cat_val.get("tests") or []:
                if not isinstance(t, dict):
                    continue
                tid = t.get("test_id")
                if not tid:
                    continue
                if t.get("skipped"):
                    # The model cannot take this input (a vision test on a
                    # text-only model): it was not tested, and did not fail.
                    continue

                if tid not in stats:
                    stats[tid] = {
                        "models_tested": [],
                        "models_passed": [],
                        "models_failed": [],
                        "models_tested_count": 0,
                        "models_passed_count": 0,
                        "models_failed_count": 0,
                        "is_out_of_date": False,
                        "out_of_date_count": 0,
                        "out_of_date_models": [],
                        "last_run": None,
                        "models_scores": {},
                        "models_lint": {},
                        "models_breakdown": {},
                        "models_last_run": {},
                        "models_run_count": {},
                        "models_fail_count": {},
                        "models_latency": {},
                        "models_tokens": {},
                        "models_speed": {},
                    }

                st = stats[tid]
                if model_name not in st["models_tested"]:
                    st["models_tested"].append(model_name)
                    st["models_tested_count"] += 1

                    # Track each model's most recent score for the Test Browser card
                    # (used to show the highest human-rated model alongside its score).
                    score = t.get("score", 0)
                    if isinstance(score, str):
                        try:
                            score = float(score)
                        except (TypeError, ValueError):
                            score = 0
                    st["models_scores"][model_name] = score

                    st["models_lint"][model_name] = t.get("lint_passed", t.get("code_ran") is not False)

                    # Per-model score breakdown so the dashboard can explain WHY a
                    # model scored what it did (execution, functional check, code
                    # quality notes, watermark, and any error) instead of showing a
                    # bare number.
                    st["models_breakdown"][model_name] = {
                        "score": score,
                        "functional_pass": t.get("functional_pass"),
                        "code_ran": t.get("code_ran"),
                        "code_score": t.get("code_score"),
                        "lint_passed": t.get("lint_passed"),
                        "code_quality": (t.get("code_quality") or {}).get("score"),
                        "code_quality_notes": (t.get("code_quality") or {}).get("notes") or [],
                        "code_quality_lang": (t.get("code_quality") or {}).get("language"),
                        "watermark": (t.get("watermark") or {}).get("score"),
                        "watermark_flags": (t.get("watermark") or {}).get("flags") or [],
                        "rubric": t.get("rubric"),
                        "error": t.get("error") or t.get("code_error") or "",
                        "last_run": t.get("last_run"),
                    }

                    passed = bool(t.get("success", False) or (t.get("score", 0) >= 50))
                    if passed:
                        st["models_passed"].append(model_name)
                        st["models_passed_count"] += 1
                    else:
                        st["models_failed"].append(model_name)
                        st["models_failed_count"] += 1

                    run_time = t.get("last_run") or data.get("last_updated") or data.get("generated_at")
                    if run_time and (not st["last_run"] or run_time > st["last_run"]):
                        st["last_run"] = run_time
                    if run_time:
                        st["models_last_run"][model_name] = run_time

                    st["models_run_count"][model_name] = int(t.get("run_count") or 1)
                    st["models_fail_count"][model_name] = int(t.get("fail_count") or (0 if passed else 1))

                    latency = t.get("latency")
                    if isinstance(latency, str):
                        try:
                            latency = float(latency)
                        except (TypeError, ValueError):
                            latency = None
                    if latency is None:
                        eval_ns = t.get("eval_duration") or 0
                        prompt_ns = t.get("prompt_eval_duration") or 0
                        try:
                            latency = (float(eval_ns) + float(prompt_ns)) / 1e9
                        except (TypeError, ValueError):
                            latency = 0.0
                    st["models_latency"][model_name] = float(latency or 0.0)

                    tokens = t.get("tokens_generated")
                    try:
                        tokens = int(tokens or 0)
                    except (TypeError, ValueError):
                        tokens = 0
                    st["models_tokens"][model_name] = tokens
                    speed = (tokens / float(latency)) if latency else 0.0
                    st["models_speed"][model_name] = round(speed, 2)

                    cur_test = current_tests.get(tid)
                    if cur_test:
                        cur_hash = _compute_test_hash(cur_test)
                        rec_hash = t.get("test_hash")
                        rec_prompt = (t.get("prompt") or "").strip()
                        cur_prompt = (cur_test.get("prompt") or "").strip()

                        is_outdated = False
                        if rec_hash:
                            is_outdated = rec_hash != cur_hash
                        elif cur_prompt:
                            is_outdated = not (rec_prompt.startswith(cur_prompt) or rec_prompt == cur_prompt)

                        if is_outdated:
                            st["is_out_of_date"] = True
                            if model_name not in st["out_of_date_models"]:
                                st["out_of_date_models"].append(model_name)
                                st["out_of_date_count"] += 1

    # Source of truth: per-model records (most recent, incremental saves).
    # Merged *_benchmarks_latest.json files are deliberately NOT scanned here -
    # they can contain stale/restored data that predates the current test schema
    # and inflates run counts on cards that were never actually benchmarked.
    models_dir = benchmark.MODELS_DIR
    if models_dir.exists():
        for fp in sorted(models_dir.glob("general_*.json")):
            try:
                with open(fp, encoding="utf-8") as fh:
                    data = json.load(fh)
            except Exception:
                continue

            model_name = data.get("model") or fp.stem.replace("general_", "")
            for run in data.get("results") or []:
                _record_run(data, model_name, run)

    return stats


def _multistep_success(value) -> bool:
    """Normalize a multistep success flag (bool or 'True'/'False' string)."""
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes", "pass", "passed")
    return bool(value)


def _get_multistep_stats() -> dict[str, dict]:
    """Aggregate run stats for multi-step workflows from per-model result files.

    Multistep workflows live outside benchmark_tests.json, so they need their
    own scan (data/multistep_benchmarks/models/multistep_*.json). Returns the
    same stat shape as _get_test_benchmark_stats (minus outdated tracking,
    which compares prompt hashes that multistep task records don't carry).
    """
    stats: dict[str, dict] = {}
    try:
        models_dir = multistep_benchmark.MODELS_DIR
    except Exception:
        return stats
    if not models_dir.exists():
        return stats
    for fp in sorted(models_dir.glob("multistep_*.json")):
        try:
            with open(fp, encoding="utf-8") as fh:
                data = json.load(fh)
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        for run in data.get("results") or []:
            if not isinstance(run, dict):
                continue
            run_time = run.get("timestamp") or data.get("generated_at")
            model_name = run.get("model") or data.get("model") or fp.stem.replace("multistep_", "")
            for t in run.get("tasks") or []:
                if not isinstance(t, dict):
                    continue
                tid = t.get("test_id") or t.get("id")
                if not tid:
                    continue
                if tid not in stats:
                    stats[tid] = {
                        "models_tested": [],
                        "models_passed": [],
                        "models_failed": [],
                        "models_tested_count": 0,
                        "models_passed_count": 0,
                        "models_failed_count": 0,
                        "is_out_of_date": False,
                        "out_of_date_count": 0,
                        "out_of_date_models": [],
                        "last_run": None,
                        "models_scores": {},
                        "models_lint": {},
                        "models_breakdown": {},
                        "models_last_run": {},
                        "models_run_count": {},
                        "models_fail_count": {},
                        "models_latency": {},
                        "models_tokens": {},
                        "models_speed": {},
                    }
                st = stats[tid]
                score = t.get("score", 0)
                if isinstance(score, str):
                    try:
                        score = float(score)
                    except (TypeError, ValueError):
                        score = 0
                passed = _multistep_success(t.get("success")) or (score >= 50)
                if model_name not in st["models_tested"]:
                    st["models_tested"].append(model_name)
                    st["models_tested_count"] += 1
                    st["models_scores"][model_name] = score
                    st["models_lint"][model_name] = passed
                    st["models_breakdown"][model_name] = {
                        "score": score,
                        "functional_pass": passed,
                        "code_ran": passed,
                        "code_score": score,
                        "lint_passed": passed,
                        "code_quality": None,
                        "code_quality_notes": [],
                        "code_quality_lang": None,
                        "watermark": None,
                        "watermark_flags": [],
                        "rubric": None,
                        "error": t.get("error") or "",
                        "last_run": run_time,
                    }
                    if passed:
                        st["models_passed"].append(model_name)
                        st["models_passed_count"] += 1
                    else:
                        st["models_failed"].append(model_name)
                        st["models_failed_count"] += 1
                else:
                    # Keep the best score across repeated runs of the same model.
                    if score > st["models_scores"].get(model_name, 0):
                        st["models_scores"][model_name] = score
                if run_time and (not st["last_run"] or run_time > st["last_run"]):
                    st["last_run"] = run_time
                if run_time:
                    prev = st["models_last_run"].get(model_name)
                    if not prev or run_time > prev:
                        st["models_last_run"][model_name] = run_time
                st["models_run_count"][model_name] = st["models_run_count"].get(model_name, 0) + 1
                if not passed:
                    st["models_fail_count"][model_name] = st["models_fail_count"].get(model_name, 0) + 1
                else:
                    st["models_fail_count"].setdefault(model_name, 0)
                try:
                    latency = float(t.get("latency") or 0.0)
                except (TypeError, ValueError):
                    latency = 0.0
                st["models_latency"][model_name] = latency
                try:
                    tokens = int(t.get("tokens_generated") or 0)
                except (TypeError, ValueError):
                    tokens = 0
                st["models_tokens"][model_name] = tokens
                st["models_speed"][model_name] = round(tokens / latency, 2) if latency else 0.0
    return stats


def _get_shared_llm_stats(current_tasks: dict[str, dict] | None = None) -> dict[str, dict]:
    """Aggregate per-task run stats from SharedLLM per-model result files.

    SharedLLM tasks live in code, not ``benchmark_tests.json``, so the Test
    Browser needs this scan to show the same tested/passed/latency badges as
    file-based tests. Returns the same stat shape as
    :func:`_get_test_benchmark_stats`.
    """
    stats: dict[str, dict] = {}
    try:
        models_dir = shared_llm_benchmark.MODELS_DIR
    except Exception:
        return stats
    if not models_dir.exists():
        return stats
    if current_tasks is None:
        try:
            current_tasks = {
                t["id"]: t
                for t in shared_llm_benchmark.get_all_tasks()
                if isinstance(t, dict) and t.get("id")
            }
        except Exception:
            current_tasks = {}

    for fp in sorted(models_dir.glob("shared_*.json")):
        try:
            with open(fp, encoding="utf-8") as fh:
                data = json.load(fh)
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        for run in data.get("results") or []:
            if not isinstance(run, dict):
                continue
            run_time = run.get("timestamp") or data.get("generated_at")
            model_name = run.get("model") or data.get("model") or fp.stem.replace("shared_", "")
            for t in run.get("tasks") or []:
                if not isinstance(t, dict):
                    continue
                tid = t.get("test_id") or t.get("id")
                if not tid:
                    continue
                if tid not in stats:
                    stats[tid] = {
                        "models_tested": [],
                        "models_passed": [],
                        "models_failed": [],
                        "models_tested_count": 0,
                        "models_passed_count": 0,
                        "models_failed_count": 0,
                        "is_out_of_date": False,
                        "out_of_date_count": 0,
                        "out_of_date_models": [],
                        "last_run": None,
                        "models_scores": {},
                        "models_lint": {},
                        "models_breakdown": {},
                        "models_last_run": {},
                        "models_run_count": {},
                        "models_fail_count": {},
                        "models_latency": {},
                        "models_tokens": {},
                        "models_speed": {},
                    }
                st = stats[tid]
                passed = _multistep_success(t.get("success"))
                score = 100.0 if passed else 0.0
                if model_name not in st["models_tested"]:
                    st["models_tested"].append(model_name)
                    st["models_tested_count"] += 1
                if passed:
                    if model_name not in st["models_passed"]:
                        st["models_passed"].append(model_name)
                        st["models_passed_count"] += 1
                    if model_name in st["models_failed"]:
                        st["models_failed"].remove(model_name)
                        st["models_failed_count"] -= 1
                elif model_name not in st["models_passed"] and model_name not in st["models_failed"]:
                    st["models_failed"].append(model_name)
                    st["models_failed_count"] += 1
                try:
                    prev_score = float(st["models_scores"].get(model_name, 0.0))
                except (TypeError, ValueError):
                    prev_score = 0.0
                st["models_scores"][model_name] = max(prev_score, score)
                st["models_lint"][model_name] = passed

                raw_validation = t.get("validation")
                validation: dict[str, Any] = raw_validation if isinstance(raw_validation, dict) else {}
                error = t.get("error") or validation.get("error") or ""
                if not error and isinstance(validation.get("failed_cases"), list):
                    failed_cases = validation["failed_cases"]
                    if failed_cases:
                        error = "failed: " + ", ".join(str(x) for x in failed_cases[:4])
                st["models_breakdown"][model_name] = {
                    "score": score,
                    "functional_pass": passed,
                    "code_ran": passed,
                    "code_score": score,
                    "lint_passed": passed,
                    "code_quality": None,
                    "code_quality_notes": [],
                    "code_quality_lang": None,
                    "watermark": None,
                    "watermark_flags": [],
                    "rubric": None,
                    "error": error,
                    "last_run": run_time,
                }

                if run_time and (not st["last_run"] or run_time > st["last_run"]):
                    st["last_run"] = run_time
                if run_time:
                    prev_run = st["models_last_run"].get(model_name)
                    if not prev_run or run_time > prev_run:
                        st["models_last_run"][model_name] = run_time
                st["models_run_count"][model_name] = st["models_run_count"].get(model_name, 0) + 1
                if not passed:
                    st["models_fail_count"][model_name] = st["models_fail_count"].get(model_name, 0) + 1
                else:
                    st["models_fail_count"].setdefault(model_name, 0)

                try:
                    latency = float(t.get("latency") or 0.0)
                except (TypeError, ValueError):
                    latency = 0.0
                st["models_latency"][model_name] = latency
                try:
                    tokens = int(t.get("tokens_generated") or 0)
                except (TypeError, ValueError):
                    tokens = 0
                st["models_tokens"][model_name] = tokens
                st["models_speed"][model_name] = round(tokens / latency, 2) if latency else 0.0

                cur_test = current_tasks.get(tid)
                if cur_test:
                    rec_prompt = (t.get("prompt") or "").strip()
                    cur_prompt = (cur_test.get("prompt") or "").strip()
                    if rec_prompt and cur_prompt and not (
                        rec_prompt.startswith(cur_prompt) or rec_prompt == cur_prompt
                    ):
                        st["is_out_of_date"] = True
                        if model_name not in st["out_of_date_models"]:
                            st["out_of_date_models"].append(model_name)
                            st["out_of_date_count"] = len(st["out_of_date_models"])
    return stats


def _test_browser_stats(st: dict) -> dict:
    """Common Test Browser stat fields shared by file and code-registered tests."""
    return {
        "models_tested_count": st.get("models_tested_count", 0),
        "models_passed_count": st.get("models_passed_count", 0),
        "models_failed_count": st.get("models_failed_count", 0),
        "models_tested": st.get("models_tested", []),
        "models_passed": st.get("models_passed", []),
        "models_scores": st.get("models_scores", {}),
        "models_lint": st.get("models_lint", {}),
        "models_breakdown": st.get("models_breakdown", {}),
        "models_last_run": st.get("models_last_run", {}),
        "models_run_count": st.get("models_run_count", {}),
        "models_fail_count": st.get("models_fail_count", {}),
        "models_latency": st.get("models_latency", {}),
        "models_tokens": st.get("models_tokens", {}),
        "models_speed": st.get("models_speed", {}),
        "is_out_of_date": st.get("is_out_of_date", False),
        "out_of_date_count": st.get("out_of_date_count", 0),
        "out_of_date_models": st.get("out_of_date_models", []),
        "last_run": st.get("last_run"),
    }


def _outdated_test_ids(models: list[str]) -> list[str]:
    """Return the test IDs whose definitions have changed for any of the given
    models. Used by ``outdated_only`` runs so a model can redo just the
    benchmarks whose prompts/config have been updated since its last run."""
    stats = _get_test_benchmark_stats()
    ids = []
    for tid, st in stats.items():
        if not st.get("is_out_of_date"):
            continue
        outdated_models = st.get("out_of_date_models", [])
        if any(m in outdated_models for m in models):
            ids.append(tid)
        else:
            outdated_sanitized = {re.sub(r"[/:.]", "_", x) for x in outdated_models}
            if any(re.sub(r"[/:.]", "_", m) in outdated_sanitized for m in models):
                ids.append(tid)
    return ids


@app.route("/api/tests")
def get_tests():
    """Return list of all available tests dynamically loaded from configs,
    annotated with run statistics and currency (out-of-date status)."""
    try:
        all_tests = []
        run_stats = _get_test_benchmark_stats()
        # Multi-step workflows live outside benchmark_tests.json - merge their
        # stats so the Test Browser lists every benchmark, not just file-based
        # tests. File-based stats win on the (unexpected) id collision.
        for _ms_tid, _ms_st in _get_multistep_stats().items():
            run_stats.setdefault(_ms_tid, _ms_st)

        # SharedLLM tasks are registered in code, not benchmark_tests.json.
        # Fetch them once so stats currency and the card list agree, and let
        # file-based/multistep stats win on an (unexpected) id collision.
        try:
            _shared_tasks = shared_llm_benchmark.get_all_tasks()
        except Exception:
            _shared_tasks = []
        _shared_by_id = {
            t["id"]: t
            for t in _shared_tasks
            if isinstance(t, dict) and t.get("id")
        }
        for _sl_tid, _sl_st in _get_shared_llm_stats(_shared_by_id).items():
            run_stats.setdefault(_sl_tid, _sl_st)

        for cat, t in _iter_all_tests():
            tid = t["id"]
            st = run_stats.get(tid, {})
            all_tests.append(
                {
                    "id": tid,
                    "category": cat,
                    "label": t.get("label", tid),
                    "type": t.get("type", "functional"),
                    "kind": t.get("kind", "text"),
                    "prompt": t.get("prompt", ""),
                    "expected": t.get("expected", ""),
                    "attachments": _test_attachment_meta(t),
                    "test_hash": _compute_test_hash(t),
                    "models_tested_count": st.get("models_tested_count", 0),
                    "models_passed_count": st.get("models_passed_count", 0),
                    "models_failed_count": st.get("models_failed_count", 0),
                    "models_tested": st.get("models_tested", []),
                    "models_passed": st.get("models_passed", []),
                    "models_scores": st.get("models_scores", {}),
                    "models_lint": st.get("models_lint", {}),
                    "models_breakdown": st.get("models_breakdown", {}),
                    "models_last_run": st.get("models_last_run", {}),
                    "models_run_count": st.get("models_run_count", {}),
                    "models_fail_count": st.get("models_fail_count", {}),
                    "models_latency": st.get("models_latency", {}),
                    "models_tokens": st.get("models_tokens", {}),
                    "models_speed": st.get("models_speed", {}),
                    "is_out_of_date": st.get("is_out_of_date", False),
                    "out_of_date_count": st.get("out_of_date_count", 0),
                    "out_of_date_models": st.get("out_of_date_models", []),
                    "last_run": st.get("last_run"),
                }
            )
        for perf_id, perf_label in [
            ("perf_medium", "Performance: Medium Load (800 tokens)"),
            ("perf_long", "Performance: Long Load (1000 tokens)"),
        ]:
            st = run_stats.get(perf_id, {})
            all_tests.append(
                {
                    "id": perf_id,
                    "category": "performance",
                    "label": perf_label,
                    "type": "performance",
                    "kind": "text",
                    "prompt": "",
                    "expected": "",
                    "attachments": [],
                    "test_hash": perf_id,
                    "models_tested_count": st.get("models_tested_count", 0),
                    "models_passed_count": st.get("models_passed_count", 0),
                    "models_failed_count": st.get("models_failed_count", 0),
                    "models_tested": st.get("models_tested", []),
                    "models_passed": st.get("models_passed", []),
                    "models_scores": st.get("models_scores", {}),
                    "models_lint": st.get("models_lint", {}),
                    "models_last_run": st.get("models_last_run", {}),
                    "models_run_count": st.get("models_run_count", {}),
                    "models_fail_count": st.get("models_fail_count", {}),
                    "models_latency": st.get("models_latency", {}),
                    "models_tokens": st.get("models_tokens", {}),
                    "models_speed": st.get("models_speed", {}),
                    "is_out_of_date": st.get("is_out_of_date", False),
                    "out_of_date_count": st.get("out_of_date_count", 0),
                    "out_of_date_models": st.get("out_of_date_models", []),
                    "last_run": st.get("last_run"),
                }
            )
        # Multi-step agentic workflows (e.g. glider_2026_house): registered in
        # code, not in benchmark_tests.json. Same card shape so the browser,
        # filters, preview, and winning-response replay all work unchanged.
        try:
            _ms_workflows = multistep_benchmark.get_all_workflows()
        except Exception:
            _ms_workflows = []
        for w in _ms_workflows:
            if not isinstance(w, dict) or not w.get("id"):
                continue
            st = run_stats.get(w["id"], {})
            _ms_steps = w.get("steps") or []
            _ms_step_labels = [s.get("label") or s.get("step_id") or "" for s in _ms_steps if isinstance(s, dict)]
            _ms_prompt = (w.get("description") or "").strip()
            if _ms_step_labels:
                _ms_prompt = (_ms_prompt + "\n\nSteps: " + " | ".join(_ms_step_labels)).strip()
            all_tests.append(
                {
                    "id": w["id"],
                    "category": w.get("category", "multistep"),
                    "label": w.get("label", w["id"]),
                    "type": "multistep",
                    "kind": "multistep",
                    "prompt": _ms_prompt,
                    "expected": "",
                    "attachments": [],
                    "test_hash": f"multistep:{w['id']}",
                    "models_tested_count": st.get("models_tested_count", 0),
                    "models_passed_count": st.get("models_passed_count", 0),
                    "models_failed_count": st.get("models_failed_count", 0),
                    "models_tested": st.get("models_tested", []),
                    "models_passed": st.get("models_passed", []),
                    "models_scores": st.get("models_scores", {}),
                    "models_lint": st.get("models_lint", {}),
                    "models_breakdown": st.get("models_breakdown", {}),
                    "models_last_run": st.get("models_last_run", {}),
                    "models_run_count": st.get("models_run_count", {}),
                    "models_fail_count": st.get("models_fail_count", {}),
                    "models_latency": st.get("models_latency", {}),
                    "models_tokens": st.get("models_tokens", {}),
                    "models_speed": st.get("models_speed", {}),
                    "is_out_of_date": st.get("is_out_of_date", False),
                    "out_of_date_count": st.get("out_of_date_count", 0),
                    "out_of_date_models": st.get("out_of_date_models", []),
                    "last_run": st.get("last_run"),
                }
            )

        # SharedLLM suite tasks are registered in code, not benchmark_tests.json.
        # Add them last and skip collisions so a file-based test always wins.
        _seen_ids = {t["id"] for t in all_tests}
        for _task in _shared_tasks:
            if not isinstance(_task, dict) or not _task.get("id"):
                continue
            _tid = _task["id"]
            if _tid in _seen_ids:
                continue
            _seen_ids.add(_tid)
            _st = run_stats.get(_tid, {})
            all_tests.append(
                {
                    "id": _tid,
                    "category": _task.get("category", "shared_llm"),
                    "label": _task.get("label", _tid),
                    "type": "shared_llm",
                    "kind": "shared_llm",
                    "prompt": _task.get("prompt", ""),
                    "expected": _task.get("expected", ""),
                    "attachments": _test_attachment_meta(_task),
                    "test_hash": _compute_test_hash(_task),
                    **_test_browser_stats(_st),
                }
            )
        return jsonify({"tests": all_tests})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


def _iter_all_tests():
    """Yield (category, test) pairs from the dynamic tests config.

    Iterates the loaded config directly so any category present in
    benchmark_tests.json (including future ones) is browsable without a
    hardcoded method lookup.
    """
    for cat, tests in benchmark.tests_config.items():
        for t in tests:
            entry = dict(t)
            entry["category"] = cat
            yield cat, entry


def _find_test(test_id):
    """Return (category, test) for the given test id or None."""
    for cat, t in _iter_all_tests():
        if t.get("id") == test_id:
            return cat, t
    # Multi-step workflows are registered in code, not benchmark_tests.json.
    try:
        for w in multistep_benchmark.get_all_workflows():
            if isinstance(w, dict) and w.get("id") == test_id:
                entry = {
                    "id": w["id"],
                    "category": w.get("category", "multistep"),
                    "label": w.get("label", w["id"]),
                    "type": "multistep",
                    "kind": "multistep",
                    "prompt": (w.get("description") or "").strip(),
                }
                return entry["category"], entry
    except Exception:
        pass
    # SharedLLM tasks are registered in code, not benchmark_tests.json.
    try:
        for t in shared_llm_benchmark.get_all_tasks():
            if isinstance(t, dict) and t.get("id") == test_id:
                entry = dict(t)
                entry["type"] = "shared_llm"
                entry["kind"] = "shared_llm"
                entry.setdefault("category", "shared_llm")
                return entry["category"], entry
    except Exception:
        pass
    return None, None


def _test_attachment_meta(test):
    """Return lightweight attachment metadata for a test (no file contents)."""
    meta = []
    for att in test.get("attachments", []):
        meta.append(
            {
                "name": att.get("name", "attachment"),
                "mime": att.get("mime", "application/octet-stream"),
                "kind": att.get("kind", "file"),
            }
        )
    return meta


def _resolve_attachment(test, att_name):
    """Resolve an attachment to bytes, or None if it cannot be found.

    Supports three storage modes (fully dynamic, nothing hardcoded):
      - inline base64: {"name": ..., "data_base64": "..."}
      - file path relative to repo root: {"name": ..., "path": "data/..."}
      - URL: {"name": ..., "url": "https://..."}
    """
    for att in test.get("attachments", []):
        if att.get("name") != att_name:
            continue
        if att.get("data_base64"):
            try:
                import base64

                return base64.b64decode(att["data_base64"]), att.get("mime", "application/octet-stream")
            except Exception:
                return None
        if att.get("text") is not None:
            return att["text"].encode("utf-8"), att.get("mime", "application/octet-stream")
        if att.get("data"):
            data = att["data"]
            if isinstance(data, str):
                try:
                    import base64

                    data = base64.b64decode(data)
                except Exception:
                    data = data.encode("utf-8")
            return data, att.get("mime", "application/octet-stream")
        if att.get("path"):
            base_dir = Path(__file__).resolve().parent.parent
            full = (base_dir / att["path"]).resolve()
            if not full.is_relative_to(base_dir):
                return None
            try:
                return full.read_bytes(), att.get("mime", "application/octet-stream")
            except Exception:
                return None
        if att.get("url"):
            try:
                import httpx

                resp = httpx.get(att["url"], timeout=15)
                resp.raise_for_status()
                return resp.content, att.get("mime", resp.headers.get("content-type", "application/octet-stream"))
            except Exception:
                return None
    return None


@app.route("/api/tests/<test_id>/attachment/<att_name>")
def get_test_attachment(test_id, att_name):
    """Serve a test attachment for inline preview or download (?download=1)."""
    try:
        _cat, test = _find_test(test_id)
        if not test:
            return jsonify({"error": "test not found"}), 404
        result = _resolve_attachment(test, att_name)
        if not result:
            return jsonify({"error": "attachment not found"}), 404
        data, mime = result
        download = request.args.get("download") == "1"
        from io import BytesIO

        return send_file(
            BytesIO(data),
            mimetype=mime,
            as_attachment=download,
            download_name=att_name,
        )
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/tests/<test_id>/download")
def download_test(test_id):
    """Download a single test definition (id, kind, prompt, attachments metadata)."""
    try:
        _cat, test = _find_test(test_id)
        if not test:
            return jsonify({"error": "test not found"}), 404
        payload = {
            "id": test.get("id"),
            "kind": test.get("kind", "text"),
            "label": test.get("label", test.get("id")),
            "category": _cat,
            "prompt": test.get("prompt", ""),
            "expected": test.get("expected"),
            "num_predict": test.get("num_predict"),
            "attachments": _test_attachment_meta(test),
        }
        from io import BytesIO

        return send_file(
            BytesIO(json.dumps(payload, indent=2).encode("utf-8")),
            mimetype="application/json",
            as_attachment=True,
            download_name=f"{test.get('id', 'test')}.json",
        )
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/tests/<test_id>/responses")
def get_test_responses(test_id):
    """Return model-produced responses for a test (e.g. games) so they can be
    downloaded or played directly from the Test Browser. Scans per-model result
    files and returns every non-empty response keyed by model, keeping the
    longest response per model.
    """
    try:
        _cat, test = _find_test(test_id)
        if not test:
            return jsonify({"error": "test not found"}), 404
        out = []
        # SharedLLM tasks are prompt/validation benchmarks; they have no
        # generated artifact to replay in the Test Browser.
        if (test.get("type") or "") == "shared_llm":
            return jsonify({"test_id": test_id, "responses": []})
        # Multi-step tasks store the game HTML in task records, not in
        # general_* files - scan the multistep per-model results instead.
        if (test.get("type") or "") == "multistep":
            try:
                _ms_dir = multistep_benchmark.MODELS_DIR
                _ms_files = sorted(_ms_dir.glob("multistep_*.json")) if _ms_dir.exists() else []
            except Exception:
                _ms_files = []
            for fp in _ms_files:
                try:
                    with open(fp, encoding="utf-8") as fh:
                        data = json.load(fh)
                except Exception:
                    continue
                if not isinstance(data, dict):
                    continue
                for run in data.get("results") or []:
                    if not isinstance(run, dict):
                        continue
                    _ms_model = run.get("model") or data.get("model") or fp.stem
                    _ms_time = run.get("timestamp") or data.get("generated_at")
                    for t in run.get("tasks") or []:
                        if not isinstance(t, dict):
                            continue
                        if (t.get("test_id") or t.get("id")) != test_id:
                            continue
                        resp = t.get("response") or ""
                        if not str(resp).strip():
                            continue
                        is_html = bool(re.search(r"<!doctype|<html|<script|<canvas", str(resp), re.I))
                        try:
                            _ms_score = float(t.get("score") or 0)
                        except (TypeError, ValueError):
                            _ms_score = 0.0
                        _ms_passed = _multistep_success(t.get("success")) or (_ms_score >= 50)
                        try:
                            _ms_tg = float(t.get("tokens_generated") or 0)
                        except (TypeError, ValueError):
                            _ms_tg = 0.0
                        try:
                            _ms_la = float(t.get("latency") or 0)
                        except (TypeError, ValueError):
                            _ms_la = 0.0
                        out.append(
                            {
                                "model": _ms_model,
                                "run_file": fp.name,
                                "response": resp,
                                "thinking": None,
                                "response_len": len(str(resp)),
                                "is_html": is_html,
                                "passed": _ms_passed,
                                "score": _ms_score,
                                "lint_passed": _ms_passed,
                                "code_error": None,
                                "code_output": None,
                                "screenshot": None,
                                "latency": t.get("latency"),
                                "tokens_generated": t.get("tokens_generated"),
                                "speed": round(_ms_tg / _ms_la, 2) if _ms_la else 0.0,
                                "run_count": 1,
                                "fail_count": 0 if _ms_passed else 1,
                                "last_run": _ms_time,
                            }
                        )
            best = {}
            for o in out:
                k = o["model"]
                if k not in best or o["response_len"] > best[k]["response_len"]:
                    best[k] = o
            return jsonify({"test_id": test_id, "responses": list(best.values())})
        models_dir = benchmark.MODELS_DIR
        if models_dir.exists():
            for fp in sorted(models_dir.glob("general_*.json")):
                try:
                    with open(fp) as fh:
                        data = json.load(fh)
                except Exception:
                    continue
                model = data.get("model") or fp.stem
                for run in data.get("results") or []:
                    if not isinstance(run, dict):
                        continue
                    for cat in run.values():
                        if not isinstance(cat, dict):
                            continue
                        for t in cat.get("tests") or []:
                            if not isinstance(t, dict):
                                continue
                            if t.get("test_id") != test_id:
                                continue
                            resp = t.get("response") or ""
                            if not resp.strip():
                                continue
                            is_html = bool(re.search(r"<!doctype|<html|<script|<canvas", resp, re.I))
                            passed = t.get("success") if "success" in t else None
                            score = t.get("score")
                            try:
                                score = float(score) if score is not None else None
                            except (TypeError, ValueError):
                                score = None
                            _tg = t.get("tokens_generated") or 0
                            try:
                                _tg = float(_tg)
                            except (TypeError, ValueError):
                                _tg = 0.0
                            _la = t.get("latency") or 0
                            try:
                                _la = float(_la)
                            except (TypeError, ValueError):
                                _la = 0.0
                            out.append(
                                {
                                    "model": model,
                                    "run_file": fp.name,
                                    "response": resp,
                                    "thinking": t.get("thinking") or None,
                                    "response_len": len(resp),
                                    "is_html": is_html,
                                    "passed": passed,
                                    "score": score,
                                    "lint_passed": t.get("lint_passed"),
                                    "code_error": t.get("code_error") or None,
                                    "code_output": t.get("code_output") or None,
                                    "screenshot": t.get("screenshot"),
                                    "latency": t.get("latency"),
                                    "tokens_generated": t.get("tokens_generated"),
                                    "speed": round(_tg / _la, 2) if _la else 0.0,
                                    "run_count": t.get("run_count") or 1,
                                    "fail_count": t.get("fail_count") or 0,
                                    "last_run": t.get("last_run") or data.get("last_updated"),
                                }
                            )
        best = {}
        for o in out:
            k = o["model"]
            if k not in best or o["response_len"] > best[k]["response_len"]:
                best[k] = o
        return jsonify({"test_id": test_id, "responses": list(best.values())})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ---------------------------------------------------------------------------
# Human ratings persistence - stored server-side so ratings survive across
# browsers / machines / sessions. File lives under DATA_DIR (default ./data)
# alongside the telemetry/benchmark JSON dumps. Frontend keeps a localStorage
# mirror for offline fallback but treats this file as the canonical store.
# ---------------------------------------------------------------------------
_RATINGS_FILE = Path(os.getenv("DATA_DIR", "data")) / "human_ratings.json"
_RATINGS_LOCK = threading.Lock()


def _load_ratings_file() -> dict:
    try:
        if _RATINGS_FILE.exists():
            with open(_RATINGS_FILE, encoding="utf-8") as fh:
                d = json.load(fh)
                return d if isinstance(d, dict) else {}
    except Exception:
        pass
    return {}


def _save_ratings_file(data: dict) -> None:
    try:
        _RATINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(_RATINGS_FILE, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, sort_keys=True)
    except Exception as e:
        print(f"[ratings] failed to save {_RATINGS_FILE}: {e}")


@app.route("/api/ratings", methods=["GET"])
def get_ratings():
    """Return the canonical human ratings store: { testId: { model: 0.5..5 } }."""
    try:
        with _RATINGS_LOCK:
            data = _load_ratings_file()
        return jsonify({"ratings": data})
    except Exception as e:
        return jsonify({"ratings": {}, "error": str(e)}), 500


@app.route("/api/ratings", methods=["POST"])
def post_rating():
    """Create/update/delete a single human rating. Body: {testId, model, rating}."""
    try:
        payload = request.get_json(silent=True) or {}
        test_id = ""
        for k in ("testId", "test_id", "testid", "id"):
            v = payload.get(k)
            if isinstance(v, str) and v.strip():
                test_id = v.strip()
                break
        model = (payload.get("model") or "").strip() if isinstance(payload.get("model"), str) else ""
        raw_rating = payload.get("rating")
        if not test_id or not model:
            return jsonify({"error": "testId and model are required"}), 400
        try:
            rating = float(raw_rating)
        except (TypeError, ValueError):
            return jsonify({"error": "invalid rating"}), 400
        # Clamp to 0..5 and snap to 0.5 increments; 0 means delete
        rating = max(0.0, min(5.0, round(rating * 2) / 2))
        with _RATINGS_LOCK:
            data = _load_ratings_file()
            if rating == 0:
                if test_id in data and model in data[test_id]:
                    del data[test_id][model]
                    if not data[test_id]:
                        del data[test_id]
            else:
                if test_id not in data:
                    data[test_id] = {}
                data[test_id][model] = rating
            _save_ratings_file(data)
        return jsonify({"ok": True, "ratings": data})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/tests/shared_llm")
def get_shared_llm_tests():
    """Return list of all SharedLLM task definitions"""
    try:
        tasks = shared_llm_benchmark.get_all_tasks()
        all_tests = [
            {
                "id": t["id"],
                "category": t["category"],
                "label": t["label"],
                "type": "shared_llm",
            }
            for t in tasks
        ]
        return jsonify({"tests": all_tests})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


def get_host_system_metrics():
    """Fetch CPU and RAM metrics from the host via psutil.
    GPU/VRAM is intentionally omitted here - the web container has no GPU device
    access. GPU data comes from the proxy via `docker exec llama-server nvidia-smi`.
    """
    import platform

    import psutil

    info = {
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "cpu_count": os.cpu_count(),
    }

    # RAM usage
    try:
        vm = psutil.virtual_memory()
        info["ram_usage"] = {
            "total_gb": round(vm.total / 1e9, 2),
            "available_gb": round(vm.available / 1e9, 2),
            "used_gb": round(vm.used / 1e9, 2),
            "used_pct": vm.percent,
        }
    except Exception as e:
        print(f"Error fetching host RAM metrics: {e}")

    # CPU usage
    try:
        info["cpu_usage"] = {
            "percent": psutil.cpu_percent(interval=None),
            "load_avg": [round(x, 2) for x in os.getloadavg()] if hasattr(os, "getloadavg") else [],
        }
    except Exception as e:
        print(f"Error fetching host CPU metrics: {e}")

    return info


@app.route("/api/proxy/status")
def get_proxy_status():
    """Fetch real-time model serving, slots, client connections, and hardware metrics from proxy"""
    import httpx

    # Dynamically find the first reachable proxy URL
    proxy_url = None
    errors = []
    for url in benchmark.PROXY_SERVER_URLS:
        try:
            with httpx.Client(timeout=1.0) as client:
                resp = client.get(f"{url}/api/version", timeout=1.0)
                if resp.status_code == 200:
                    proxy_url = url
                    break
        except Exception as e:
            errors.append(f"{url}: {e!s}")
            continue

    if not proxy_url:
        return jsonify(
            {
                "online": False,
                "error": f"Could not connect to any proxy endpoints. Tried: {', '.join(errors)}",
            }
        )

    try:
        with httpx.Client(timeout=3.0) as client:
            system_resp = client.get(f"{proxy_url}/admin/system")
            metrics_resp = client.get(f"{proxy_url}/admin/metrics")
            runtime_resp = client.get(f"{proxy_url}/admin/runtime")
            slots_resp = client.get(f"{proxy_url}/admin/slots")
            logs_resp = client.get(f"{proxy_url}/api/logs?limit=100")

            system_data = system_resp.json() if system_resp.status_code == 200 else {}

            # Overlay host CPU/RAM metrics (psutil in the web container).
            # GPU is NOT fetched here - the proxy already has it via docker exec.
            try:
                host_metrics = get_host_system_metrics()
                for k, v in host_metrics.items():
                    # Only overwrite if the proxy didn't supply the key or returned nothing
                    if k not in system_data or not system_data[k]:
                        system_data[k] = v
            except Exception as he:
                print(f"Failed to overlay host hardware metrics: {he}")

            # Normalize gpu_info → gpus so the dashboard JS always gets `data.system.gpus`
            gpu_raw = system_data.get("gpu_info", [])
            if isinstance(gpu_raw, list):
                system_data["gpus"] = gpu_raw
            else:
                # gpu_info is an error dict - leave gpus as empty list
                system_data["gpus"] = []

            return jsonify(
                {
                    "online": True,
                    "system": system_data,
                    "metrics": metrics_resp.json() if metrics_resp.status_code == 200 else {},
                    "runtime": runtime_resp.json() if runtime_resp.status_code == 200 else {},
                    "slots": slots_resp.json() if slots_resp.status_code == 200 else {},
                    "logs": logs_resp.json().get("logs", []) if logs_resp.status_code == 200 else [],
                }
            )
    except Exception as e:
        return jsonify(
            {
                "online": False,
                "error": f"Failed to fetch metrics from active proxy {proxy_url}: {e!s}",
            }
        )


@app.route("/api/sd/status")
def get_sd_status():
    """Fetch health, active model, and queue depth from Stable Diffusion proxy."""
    import httpx

    try:
        with httpx.Client(timeout=1.5) as client:
            resp = client.get(f"{PROXY_URL}/admin/sd/health", headers=get_proxy_headers())
            if resp.status_code == 200:
                data = resp.json()
                return jsonify(
                    {
                        "online": True,
                        "active_model": data.get("active_model"),
                        "last_model": data.get("last_model"),
                        "wangp_active_model": data.get("wangp_active_model"),
                        "sd_server_healthy": data.get("sd_server_healthy"),
                        "queue_depth": data.get("queue_depth"),
                        "vram_total_mb": data.get("vram_total_mb"),
                        "vram_used_mb": data.get("vram_used_mb"),
                        "vram_free_mb": data.get("vram_free_mb"),
                    }
                )
    except Exception as e:
        return jsonify({"online": False, "error": str(e)})
    return jsonify({"online": False, "error": "Proxy unresponsive"})


@app.route("/api/audio/status")
def get_audio_status():
    """Fetch audio-server health (loaded models, VRAM, voice list).

    The audio-server's own body is passed through unchanged - Kokoro under
    ``tts``, MusicGen under ``music`` (with ``music.sings`` saying whether
    the ACE-Step song engine is set up) - plus a ``breeze`` section: Breeze
    TTS 2 lives on the audio-server, but a conversation is asked for through
    the proxy's ``/v1/audio/talk``, which clears both GPU cards first, so
    the engine is only online when the health body is real and a proxy is
    reachable.
    """
    import httpx

    try:
        with httpx.Client(timeout=2.0) as client:
            resp = client.get(f"{AUDIO_SERVER_URL}/health")
            body = resp.json()
    except Exception as e:
        return jsonify({"status": "offline", "error": str(e)})
    if not isinstance(body, dict):
        body = {}
    body["breeze"] = _breeze_availability(body)
    return jsonify(body), resp.status_code


@app.route("/api/audio/tts", methods=["POST"])
def audio_tts_api():
    """Forward a TTS request to the audio-server and return wav b64 + metadata."""
    import httpx

    data = request.get_json() or {}
    try:
        # Kokoro synthesis + first model load can take a while on cold start.
        with httpx.Client(timeout=600.0) as client:
            resp = client.post(f"{AUDIO_SERVER_URL}/api/tts", json=data)
            return jsonify(resp.json()), resp.status_code
    except Exception as e:
        return jsonify({"error": str(e)}), 502


def _breeze_voice_for_request(data: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """The Breeze TTS 2 voice a talk request asks for, as ({voice}, error).

    A voice is a natural-language description (``how``) or a saved voice
    reference (``ref_b64`` + ``ref_text``). A ``profile_id`` selection is
    resolved against the saved voice profiles the audio-server lists, the
    same way the podcast render resolves one; a selection that does not name
    a profile carrying a reference is an error naming it, not a silent drop,
    because here the voice is the whole request. Exactly one error string is
    returned, empty when the voice is usable.
    """
    voice: dict[str, Any] = {}
    how = str(data.get("how") or "").strip()
    if how:
        voice["how"] = how
    ref_b64 = str(data.get("ref_b64") or "").strip()
    ref_text = str(data.get("ref_text") or "")
    if ref_b64:
        if not ref_text.strip():
            return {}, "a voice reference needs its exact words in 'ref_text'"
        voice["ref_b64"] = ref_b64
        voice["ref_text"] = ref_text
    profile_id = str(data.get("profile_id") or "").strip()
    if profile_id:
        saved = _podcast_saved_refs_by_id()
        if profile_id not in saved:
            return {}, f"no saved voice with a reference named '{profile_id}'"
        voice.update(saved[profile_id])
    if not voice:
        return {}, "describe the voice in 'how', or pick a saved voice reference"
    if len(how) > 2000:
        return {}, "the voice description must be 2000 characters or fewer"
    return voice, ""


def _upstream_error_detail(resp: Any) -> str:
    """The error a failed upstream answer carries, in plain words.

    The audio-server answers FastAPI-shaped errors (``detail``) and the
    proxy's own (``error``); either way the first 200 characters are what a
    person can act on.
    """
    try:
        body = resp.json()
    except Exception:
        return str(getattr(resp, "text", "") or "")[:200]
    if isinstance(body, dict):
        for key in ("error", "detail", "message"):
            val = body.get(key)
            if val:
                return str(val)[:200]
    return str(body)[:200]


@app.route("/api/audio/talk", methods=["POST"])
def audio_talk_api():
    """Breeze TTS 2 speech, through the proxy's ``/v1/audio/talk``.

    Two shapes go in and come out:

    * one line of speech: ``{text, how?, ref_b64?, ref_text?, profile_id?,
      speaker?}``. The voice is a natural-language description (``how``) or a
      saved voice reference (``ref_b64`` + ``ref_text``, or a ``profile_id``
      resolved against the saved voice profiles). The answer is
      ``{audio_b64, mime, meta}`` - the shape ``/api/audio/tts`` gives, so the
      player and the download need no second path.
    * a conversation: ``{speakers, lines}`` as talk_voices.check takes them
      (each line ``{speaker, text, how?}``); the answer is the engine's own
      ``{lines, voices, details}``.

    The proxy is asked rather than the audio-server directly: ``/v1/audio/talk``
    clears both GPU cards of language models first and gives the engine its
    turn, so Breeze loads beside whatever is already resident instead of on
    top of it. talk_voices places the planner and the sound model on the two
    cards together; nothing here pins the engine to one card.
    """
    import httpx

    data = request.get_json(silent=True) or {}
    lines_in = data.get("lines")
    speakers_in = data.get("speakers")
    single_speaker = ""
    if isinstance(lines_in, list) and lines_in:
        order: dict[str, Any] = {
            "speakers": speakers_in if isinstance(speakers_in, dict) else {},
            "lines": lines_in,
        }
    else:
        text = str(data.get("text") or "").strip()
        if not text:
            return jsonify({"error": "text is required (or a lines list for a whole conversation)"}), 400
        voice, error = _breeze_voice_for_request(data)
        if error:
            return jsonify({"error": error}), 400
        single_speaker = str(data.get("speaker") or "").strip() or "Narrator"
        order = {"speakers": {single_speaker: voice}, "lines": [{"speaker": single_speaker, "text": text}]}

    proxy = _find_proxy_url()
    if proxy is None:
        return jsonify({
            "error": "Breeze TTS 2 needs the proxy (/v1/audio/talk) to free both GPUs first, "
                     "but no proxy is reachable; use Kokoro instead",
        }), 503
    try:
        # One order can hold 200 lines and the engine loads on first use; the
        # proxy itself allows 1800 s, so the bridge must not cut it shorter.
        with httpx.Client(timeout=1800.0) as client:
            resp = client.post(f"{proxy}/v1/audio/talk", json=order)
    except Exception as e:
        return jsonify({"error": f"Breeze TTS 2 unreachable: {e}"}), 502
    if resp.status_code != 200:
        return jsonify({"error": f"Breeze TTS 2 rejected the order: {_upstream_error_detail(resp)}"}), resp.status_code
    try:
        body = resp.json()
    except ValueError:
        return jsonify({"error": "Breeze TTS 2 answered with something that is not JSON"}), 502
    lines = body.get("lines") if isinstance(body, dict) else None
    if single_speaker:
        first = lines[0] if isinstance(lines, list) and lines and isinstance(lines[0], dict) else {}
        audio_b64 = str(first.get("audio_b64") or "")
        if not audio_b64:
            return jsonify({"error": "Breeze TTS 2 returned no audio for the line"}), 502
        details = body.get("details") if isinstance(body.get("details"), dict) else {}
        return jsonify({
            "audio_b64": audio_b64,
            "mime": "audio/wav",
            "meta": {"engine": "breeze-tts-2", "speaker": single_speaker, "lines": 1, **details},
        })
    return jsonify(body), resp.status_code


@app.route("/api/audio/music", methods=["POST"])
def audio_music_api():
    """Forward a music generation request to the audio-server."""
    import httpx

    data = request.get_json() or {}
    try:
        with httpx.Client(timeout=900.0) as client:
            resp = client.post(f"{AUDIO_SERVER_URL}/api/music", json=data)
            return jsonify(resp.json()), resp.status_code
    except Exception as e:
        return jsonify({"error": str(e)}), 502


@app.route("/api/audio/song", methods=["POST"])
def audio_song_api():
    """An ACE-Step song (or one stem of one), through the proxy's ``/v1/audio/music``.

    Two shapes:

    * a new song: ``{caption|prompt, lyrics?, instrumental?, duration?, bpm?,
      key?, seed?}``. ``lyrics`` left out or empty is instrumental, ``"auto"``
      lets the engine write the words, anything else is sung as given. The
      answer is ``{audio_b64, mime, meta}`` with the engine's own details
      (duration, seed, key, bpm, the cards it ran on) in ``meta``.
    * a stem of a song that exists: ``{task_type: "separate", source_b64,
      track}``. The proxy sends this to the audio-server's ``/song``, which
      takes the part out with demucs on the cards; ``track`` is one of the
      parts the audio-server names (vocals, drums, bass, guitar, keyboard,
      instruments - the song without its voice).

    The proxy is asked rather than the music-server directly: ``/v1/audio/music``
    clears both GPU cards of language models first and gives the song its turn,
    the same as a picture. The song engine places its composer and its sound
    model on the two cards together; nothing here pins it to one card.
    """
    import base64 as _b64

    import httpx

    data = request.get_json(silent=True) or {}
    if str(data.get("task_type") or "").strip() == "separate" or (data.get("source_b64") and data.get("track")):
        source = str(data.get("source_b64") or "").strip()
        track = str(data.get("track") or "").strip().lower()
        if not source:
            return jsonify({"error": "source_b64 is required to take a stem out of a song"}), 400
        if not track:
            return jsonify({"error": "track is required: the part to take out (vocals, drums, bass, ...)"}), 400
        order: dict[str, Any] = {"task_type": "separate", "source_b64": source, "track": track}
    else:
        caption = str(data.get("caption") or data.get("prompt") or "").strip()
        if not caption:
            return jsonify({"error": "caption is required: describe the song"}), 400
        lyrics = data.get("lyrics")
        if data.get("instrumental") or not str(lyrics or "").strip():
            lyrics = "[Instrumental]"
        elif str(lyrics).strip().lower() == "auto":
            lyrics = ""
        order = {"caption": caption, "lyrics": str(lyrics)}
        duration = data.get("duration")
        if duration is None:
            duration = data.get("duration_s")
        if duration is not None and duration != "":
            try:
                duration_s = float(duration)
            except (TypeError, ValueError):
                return jsonify({"error": "duration must be a number of seconds"}), 400
            if not 10 <= duration_s <= 240:
                return jsonify({"error": "duration must be within 10..240 seconds"}), 400
            order["duration"] = duration_s
        bpm = data.get("bpm")
        if bpm is not None and bpm != "":
            try:
                bpm_f = float(bpm)
            except (TypeError, ValueError):
                return jsonify({"error": "bpm must be a whole number"}), 400
            if not bpm_f.is_integer():
                return jsonify({"error": "bpm must be a whole number"}), 400
            if not 30 <= int(bpm_f) <= 300:
                return jsonify({"error": "bpm must be within 30..300"}), 400
            order["bpm"] = int(bpm_f)
        key = str(data.get("key") or "").strip()
        if key:
            order["keyscale"] = key
        seed = data.get("seed")
        if seed is not None and seed != "":
            try:
                seed_f = float(seed)
            except (TypeError, ValueError):
                return jsonify({"error": "seed must be a whole number"}), 400
            if not seed_f.is_integer():
                return jsonify({"error": "seed must be a whole number"}), 400
            order["seed"] = int(seed_f)

    proxy = _find_proxy_url()
    if proxy is None:
        return jsonify({
            "error": "ACE-Step needs the proxy (/v1/audio/music) to free both GPUs first, "
                     "but no proxy is reachable; use a MusicGen clip instead",
        }), 503
    try:
        # A 240 s song composes and sounds for minutes, and the engine loads
        # on first use; the proxy itself allows 1800 s, so the bridge must not
        # cut it shorter.
        with httpx.Client(timeout=1800.0) as client:
            resp = client.post(f"{proxy}/v1/audio/music", json=order)
    except Exception as e:
        return jsonify({"error": f"the song engine is unreachable: {e}"}), 502
    if resp.status_code != 200:
        return jsonify({"error": _upstream_error_detail(resp)}), resp.status_code
    wav = resp.content
    if not wav:
        return jsonify({"error": "the song engine returned no audio"}), 502
    details: dict[str, Any] = {}
    song_header = resp.headers.get("X-Song")
    if song_header:
        try:
            parsed = json.loads(_b64.b64decode(song_header).decode("utf-8"))
            if isinstance(parsed, dict):
                details = parsed
        except Exception:
            details = {}
    return jsonify({
        "audio_b64": _b64.b64encode(wav).decode("ascii"),
        "mime": resp.headers.get("Content-Type") or "audio/wav",
        "meta": details,
    })


@app.route("/api/audio/music/jobs", methods=["POST"])
@app.route("/api/audio/music/jobs/<job_id>", methods=["GET", "DELETE"])
def audio_music_jobs_api(job_id: str = ""):
    """Songs too long to wait for in one request: ask, then look until it is done."""
    if job_id and not job_id.isalnum():
        return jsonify({"error": "no such music job"}), 404
    try:
        with httpx.Client(timeout=30.0) as client:
            resp = client.request(
                request.method, f"{AUDIO_SERVER_URL}/api/music/jobs" + (f"/{job_id}" if job_id else ""),
                json=(request.get_json(silent=True) or {}) if request.method == "POST" else None,
            )
        return jsonify(resp.json()), resp.status_code
    except (httpx.HTTPError, ValueError) as exc:
        return jsonify({"error": f"audio-server unreachable: {exc}"}), 503


@app.route("/api/audio/music/mix", methods=["POST"], defaults={"work": "mix"})
@app.route("/api/audio/music/sheets", methods=["POST"], defaults={"work": "sheets"})
def audio_music_mix_api(work: str):
    """Work for the processor: several sound files become one (audio_edit.py), or sheet music is changed by hand (music_sheets.py)."""
    try:
        with httpx.Client(timeout=900.0) as client:
            resp = client.post(f"{AUDIO_SERVER_URL}/api/music/{work}", content=request.get_data(),
                               headers={"Content-Type": "application/json"})
        return jsonify(resp.json()), resp.status_code
    except (httpx.HTTPError, ValueError) as exc:
        return jsonify({"error": f"audio-server unreachable: {exc}"}), 503


@app.route("/api/audio/unload", methods=["POST"])
def audio_unload_api():
    """Ask the audio-server to drop loaded models and free VRAM."""
    import httpx

    try:
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(f"{AUDIO_SERVER_URL}/api/unload")
            return jsonify(resp.json()), resp.status_code
    except Exception as e:
        return jsonify({"error": str(e)}), 502


@app.route("/api/audio/voices/prompts")
def audio_voice_prompts_api():
    """Read-aloud script for recording a custom voice."""
    import httpx

    try:
        with httpx.Client(timeout=15.0) as client:
            resp = client.get(f"{AUDIO_SERVER_URL}/api/voices/prompts")
            return jsonify(resp.json()), resp.status_code
    except Exception as e:
        return jsonify({"error": str(e)}), 502


@app.route("/api/audio/voices", methods=["GET", "POST"])
def audio_voices_api():
    """List custom voices, or build one from recordings (OpenVoice V2 on the audio-server)."""
    import httpx

    try:
        # Building a voice decodes the takes and loads the converter on first use.
        with httpx.Client(timeout=600.0) as client:
            if request.method == "POST":
                resp = client.post(f"{AUDIO_SERVER_URL}/api/voices", json=request.get_json() or {})
            else:
                resp = client.get(f"{AUDIO_SERVER_URL}/api/voices")
            return jsonify(resp.json()), resp.status_code
    except Exception as e:
        return jsonify({"error": str(e)}), 502


@app.route("/api/audio/voices/<pid>", methods=["PATCH", "DELETE"])
def audio_voice_item_api(pid):
    """Rename (PATCH {name}) or delete a custom voice."""
    import httpx

    try:
        with httpx.Client(timeout=30.0) as client:
            if request.method == "PATCH":
                resp = client.patch(f"{AUDIO_SERVER_URL}/api/voices/{pid}", json=request.get_json() or {})
            else:
                resp = client.delete(f"{AUDIO_SERVER_URL}/api/voices/{pid}")
            return jsonify(resp.json()), resp.status_code
    except Exception as e:
        return jsonify({"error": str(e)}), 502


# ══════════════════════════════════════════════════════════════════════════
# PODCAST STUDIO
# ══════════════════════════════════════════════════════════════════════════
#
# The mixer itself lives in web/podcast_mixer.py. Two properties of this
# placement are deliberate and worth not undoing:
#
# 1. web/ is bind-mounted read-only, so a change here needs only the
#    idle-safe restart -- not `docker compose up --build audio-server`, which
#    would rebuild a 2 GB pytorch image. Putting the mixer in audio_server.py
#    would have made every mixer change cost a rebuild.
# 2. The bed is synthesized with numpy here rather than generated by
#    MusicGen. MusicGen is a 30-second-window song model sharing an 8 GB card
#    with llama-server and sd-server, emitting at 32 kHz, licensed CC-BY-NC --
#    a poor instrument for "sustained harmony under speech" and an expensive
#    one. It is still used, for the short theme sting, where it belongs.
#
# Everything here therefore returns the *recipe* plus the audio; nothing
# holds a GPU.


def _podcast_saved_refs_by_id() -> dict[str, dict[str, Any]]:
    """Saved voice profiles that carry a Breeze TTS 2 reference, by profile id.

    The panel offers a saved voice profile as a host's reference; the render
    needs the reference audio itself (``ref_b64`` + ``ref_text``), so a
    ``profile_id`` selection is resolved against the profiles the audio
    server lists. A profile without a reference is absent from the map, so a
    selection the audio server cannot honour is dropped rather than sent to
    the engine as a bogus id.
    """
    import httpx

    out: dict[str, dict[str, Any]] = {}
    try:
        with httpx.Client(timeout=10.0) as client:
            resp = client.get(f"{AUDIO_SERVER_URL}/api/voices")
            if resp.status_code != 200:
                return out
            body = resp.json()
            profiles = body.get("voices") if isinstance(body, dict) else body
            for prof in profiles or []:
                if not isinstance(prof, dict):
                    continue
                ref_b64 = prof.get("ref_b64") or prof.get("ref")
                if ref_b64:
                    out[str(prof.get("id") or "")] = {
                        "ref_b64": str(ref_b64),
                        "ref_text": str(prof.get("ref_text") or prof.get("text") or ""),
                    }
    except Exception:
        return out
    return out


@app.route("/api/podcast/status")
def podcast_status():
    """What the Podcast Studio can currently do, without calling anything.

    Reports the audio-server and proxy state plus the bed presets and host
    pairs the mixer offers, so the panel can disable its buttons honestly
    instead of failing on click.

    ``breeze`` reports Breeze TTS 2 availability: the engine itself lives on
    the audio-server (``talk_voices.py``), but a conversation is asked for
    through the proxy's ``/v1/audio/talk``, which clears both cards first.
    Both have to be up for the lifelike path to work, so ``breeze.online`` is
    the conjunction of the two.
    """
    import httpx

    from web import podcast_mixer as mixer

    out: dict[str, Any] = {
        "audio": {"online": False},
        "proxy": {"online": False},
        "bed_presets": [
            {"id": pid, "label": cfg["label"], "prompt": cfg["prompt"], "key": cfg["key"], "bpm": cfg["bpm"]}
            for pid, cfg in mixer.BED_PRESETS.items()
        ],
        "host_pairs": [dict(p) for p in mixer.HOST_PAIRS],
        "target_sample_rate": mixer.TARGET_SR,
        "max_tts_chars": 4000,
        "breeze": {
            "online": False,
            "engine": "breeze-tts-2",
            "via": None,
            "max_lines": mixer.BREEZE_MAX_LINES,
            "max_chars": mixer.BREEZE_MAX_CHARS,
            "reason": "the audio-server and the proxy must both be reachable",
        },
    }

    body: dict[str, Any] = {}
    try:
        with httpx.Client(timeout=2.0) as client:
            resp = client.get(f"{AUDIO_SERVER_URL}/health")
            body = resp.json() if resp.status_code == 200 else {}
            out["audio"] = {
                "online": resp.status_code == 200,
                "voices": list((body.get("tts") or {}).get("voices") or []),
                "vram_free_mb": body.get("vram_free_mb"),
                "error": None if resp.status_code == 200 else f"audio-server returned {resp.status_code}",
            }
    except Exception as e:
        out["audio"] = {"online": False, "voices": [], "error": str(e)}

    proxy = _find_proxy_url()
    out["proxy"] = {"online": proxy is not None, "url": proxy}
    # Which model would write the script, so the panel can name it before the click.
    out["draft_model"] = _model_for_writing() if proxy else None
    # Breeze needs a real health body (the same bar _breeze_tts_available()
    # holds a render to), not just a 200 from whatever answers /health.
    health_ok = isinstance(body, dict) and body.get("status") == "ok"
    if out["audio"]["online"] and proxy and health_ok:
        out["breeze"]["online"] = True
        out["breeze"]["via"] = f"{proxy}/v1/audio/talk"
        out["breeze"]["reason"] = None
    return jsonify(out)


@app.route("/api/podcast/voices")
def podcast_voices():
    """The saved voice profiles a host can be cloned onto, plus the roster.

    A host only adopts a clone when its ``host_clone_<pair>_<slot>`` entry
    names one, so listing every profile here is informational; the pairing
    itself is decided at render time.

    Each roster row carries both voices a host can speak with: the Kokoro
    ``voice`` (the fast fallback) and the Breeze TTS 2 ``how`` description
    (the lifelike default), plus any optional saved voice reference. The
    saved profiles are also what the panel offers as a Breeze ``ref``.
    """
    import httpx

    from web import podcast_mixer as mixer

    saved: list[dict[str, Any]] = []
    try:
        with httpx.Client(timeout=10.0) as client:
            resp = client.get(f"{AUDIO_SERVER_URL}/api/voices")
            if resp.status_code == 200:
                body = resp.json()
                profiles = body.get("voices") if isinstance(body, dict) else body
                saved = list(profiles or [])
    except Exception as e:
        return jsonify({"error": str(e)}), 502

    roster = []
    for pair in mixer.HOST_PAIRS:
        for slot, host in zip(("a", "b"), mixer.host_roster(pair["id"]), strict=True):
            roster.append(
                {
                    "pair_id": pair["id"],
                    "slot": slot,
                    **host.to_dict(),
                    "source_gender": mixer.voice_gender(host.voice),
                }
            )
    return jsonify({"saved_profiles": saved, "roster": roster})


PODCAST_DRAFT_SYSTEM = """You write two-host podcast scripts.

Output ONLY the script. No preamble, no explanation, no markdown fences.

Rules:
- Every spoken line begins with a speaker tag: "[host_a] " or "[host_b] ".
- Alternate the two hosts. Do not let one host speak more than two turns in a row.
- Write for the ear: short sentences, one idea per sentence, no bullet points.
- Open by acknowledging the topic in the first two lines, and close by naming
  one concrete takeaway in the host's final two lines.
- Do not use headings, stage directions, sound effects or speaker labels
  outside the two tags.
- Write {target_words} words.
"""


@app.route("/api/podcast/draft", methods=["POST"])
def podcast_draft():
    """Draft a two-host script with the local model, via alpaca-proxy.

    Going through the proxy rather than the audio-server is deliberate: this
    is a text task, the proxy is the only thing that can hot-swap a model for
    it, and it is the same path every benchmark uses, so drafting exercises
    the routing the user has already configured.

    The model is whichever one is loaded, or was last, unless the caller names one. See the
    comment at the resolution for why the literal string "default" is not an
    option.
    """
    import httpx

    data = request.get_json(silent=True) or {}
    topic = str(data.get("topic") or "").strip()
    if not topic:
        return jsonify({"error": "topic is required"}), 400
    if len(topic) > 2000:
        return jsonify({"error": "topic must be 2000 characters or fewer"}), 400

    target_words = max(120, min(int(data.get("target_words") or 500), 4000))
    notes = str(data.get("notes") or "").strip()[:4000]
    model = str(data.get("model") or "").strip()

    proxy = _find_proxy_url()
    if not proxy:
        return jsonify({"error": "alpaca-proxy is not reachable, so no model can be asked for a script"}), 503

    if not model:
        # Not "default". The proxy resolves whatever name it is given against the
        # model store, and `default:latest` is not a model, so the request 404s
        # and the panel reports an opaque failure. Ask for the one that is
        # actually loaded, and when nothing is loaded say exactly that - quietly
        # picking some other model would pull gigabytes onto the card that the
        # user never asked to load. The one used last is fine; see _model_for_writing.
        model = _model_for_writing() or ""
        if not model:
            return jsonify({
                "error": "no model is loaded or was used lately, so there is nothing to draft with. "
                "Load one from the sidebar, or send a 'model' with this request.",
            }), 409

    system = PODCAST_DRAFT_SYSTEM.format(target_words=target_words)
    if notes:
        system += f"\nThe hosts must work in these notes:\n{notes}\n"

    user = f"Topic: {topic}"
    # The model name is NOT mentioned in the prompt. It used to be, back when
    # the model field carried a routing hint rather than a real model name, and
    # with a real name in it the line only tells the model it is being asked to
    # "write the script for" some model - which means nothing to it.

    try:
        with httpx.Client(timeout=600.0) as client:
            resp = client.post(
                f"{proxy}/api/chat",
                json={
                    "model": model,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    "stream": False,
                    # A script is prose, not a deliverable document: think
                    # would cost a second of latency for nothing.
                    "think": False,
                    "options": {"temperature": 0.85, "num_predict": min(4000, target_words * 3)},
                },
                headers=get_proxy_headers(),
            )
    except Exception as e:
        return jsonify({"error": f"proxy request failed: {e}"}), 502

    if resp.status_code != 200:
        return jsonify({"error": f"proxy returned {resp.status_code}", "detail": resp.text[:500]}), 502

    try:
        body = resp.json()
        content = (body.get("message") or {}).get("content") or body.get("response") or ""
    except Exception as e:
        return jsonify({"error": f"proxy returned a non-JSON body: {e}"}), 502

    from web import podcast_mixer as mixer

    raw = content
    content = mixer.extract_podcast_script(raw)
    hosts = mixer.host_roster(str(data.get("pair_id") or ""))
    turns = mixer.parse_script(content, hosts)
    spoken = mixer.spoken_turns(turns)
    if not any(t.speaker for t in spoken):
        # No tagged line at all, so the model did not write a two-host script.
        # `parse_script` deliberately keeps untagged text as an unattributed
        # turn so that a hand-written script never loses a word - but that same
        # rule would narrate a refusal aloud, which is worse than saying the
        # draft failed. The excerpt makes it obvious which of the two happened.
        return jsonify({
            "error": "the model returned no [host_a]/[host_b] lines, so there is no script to render. "
            "Try again, or write the script into the box by hand.",
            "response_excerpt": raw[:400],
            "draft_model": model,
        }), 502
    return jsonify(
        {
            "script": content,
            "turns": [t.to_dict() for t in spoken],
            "headings": [t.text for t in turns if t.is_heading],
            "turn_count": len(spoken),
            "word_count": len(content.split()),
            "hosts": [h.to_dict() for h in hosts],
            "unattributed": sum(1 for t in spoken if not t.speaker),
            "draft_model": model,
            "dropped_preamble_chars": len(raw) - len(content),
        }
    )


class _BadNumber(ValueError):
    """A render knob arrived as something that is not a number. Carries the
    field name so the 400 can name it instead of saying "invalid input"."""


@app.route("/api/podcast/render", methods=["POST"])
def podcast_render():
    """Synthesise, mix and return a finished episode.

    ``script`` is optional: send a pre-rendered ``segments`` list instead when
    the caller already has the audio. ``bed_preset`` selects a synthesized
    bed; ``sting_prompt`` asks MusicGen for a short theme instead, which is
    the one place a song generator is the right tool.

    ``tts_engine`` picks the voice: ``"breeze"`` (Breeze TTS 2, the lifelike
    default, via the proxy's ``/v1/audio/talk``) or ``"kokoro"`` (the fast
    fallback). When omitted, Breeze is used if the stack can serve it and
    Kokoro otherwise. Per-host edits ride along as ``voice_overrides``
    (``host_voice_<pair>_<slot>`` -> Kokoro voice), ``voice_hows``
    (``host_how_<pair>_<slot>`` -> Breeze description) and ``voice_refs``
    (``host_ref_<pair>_<slot>`` -> ``{ref_b64, ref_text}``, or ``{"profile_id": ...}``
    resolved against the saved voice profiles).
    """
    import base64 as _b64

    import httpx

    from web import podcast_mixer as mixer

    data = request.get_json(silent=True) or {}
    segments_in = data.get("segments")
    script = str(data.get("script") or "")
    if not segments_in and not script.strip():
        return jsonify({"error": "either a script or a pre-rendered segments list is required"}), 400

    # Every numeric knob is coerced through this. The body comes from a browser
    # panel, a hand-written curl, or a Raven tool, and a bare float() on a
    # string raises ValueError, which with no app-level error handler becomes an
    # HTML 500 - so a typo in `bed_bpm` used to be an opaque failure instead of
    # a 400 naming the field.
    def _num(key: str, default: Any) -> Any:
        raw = data.get(key)
        if raw is None or raw == "":
            return default
        try:
            return float(raw)
        except (TypeError, ValueError):
            raise _BadNumber(key, raw) from None

    def _seed(key: str = "bed_seed") -> int:
        raw = data.get(key)
        if raw is None or raw == "":
            return 0
        try:
            return int(raw)
        except (TypeError, ValueError):
            raise _BadNumber(key, raw) from None

    pair_id = str(data.get("pair_id") or "duo_warm")

    def _obj(key: str) -> dict[str, Any]:
        val = data.get(key)
        return val if isinstance(val, dict) else {}

    voice_profiles = _obj("voice_profiles")
    voice_refs = _obj("voice_refs")
    voice_overrides = _obj("voice_overrides")
    voice_hows = _obj("voice_hows")
    # The panel sends a saved voice profile's id in a ref selection; the
    # roster wants the profile's reference audio, so resolve ids first.
    wanted_refs = {
        str(ref.get("profile_id") or "").strip()
        for ref in voice_refs.values()
        if isinstance(ref, dict)
    }
    if wanted_refs:
        saved_refs = _podcast_saved_refs_by_id()
        for key, ref in list(voice_refs.items()):
            if isinstance(ref, dict):
                pid = str(ref.get("profile_id") or "").strip()
                if pid and pid in saved_refs:
                    voice_refs[key] = saved_refs[pid]
    hosts = mixer.host_roster(pair_id, voice_profiles, voice_refs)
    # The panel's per-host edits win over the curated pair: a Kokoro voice the
    # user picked, a Breeze ``how`` they reworded. Absent keys keep the curated
    # value, so a half-filled form never silences a host.
    mixer.apply_voice_overrides(hosts, pair_id, voice_overrides, voice_hows)

    # --- TTS engine ------------------------------------------------------
    # Breeze TTS 2 is the lifelike default; Kokoro + OpenVoice is the fast
    # fallback the user can always pick. When the caller does not say, the
    # engine is whichever the stack can actually serve right now.
    engine = str(data.get("tts_engine") or "").strip().lower()
    if engine not in ("breeze", "kokoro"):
        engine = "breeze" if _breeze_tts_available() else "kokoro"

    # --- turn list -------------------------------------------------------
    pre_rendered = bool(segments_in)
    if segments_in:
        segments = []
        for i, seg in enumerate(segments_in):
            if not isinstance(seg, dict):
                continue
            seg = dict(seg)
            # JSON has no bytes, so a caller's pre-rendered audio arrives
            # base64-encoded -- the same shape /api/tts returns. Decoding it
            # here means the mixer always receives raw WAV, and a caller
            # cannot silently hand the mixer a string and get a 500 from deep
            # inside it.
            wav = seg.get("wav")
            if isinstance(wav, str):
                try:
                    seg["wav"] = _b64.b64decode(wav)
                except Exception:
                    return jsonify({"error": f"segment {i} has a 'wav' that is not valid base64"}), 400
            segments.append(seg)
    else:
        turns = mixer.spoken_turns(mixer.parse_script(script, hosts))
        if not turns:
            return jsonify({"error": "the script produced no spoken turns"}), 400
        # Breeze TTS 2 caps a line at 900 characters (talk_voices.MAX_CHARS),
        # far tighter than Kokoro's 4000, so a long turn becomes several lines.
        chunk_cap = mixer.BREEZE_MAX_CHARS if engine == "breeze" else 3800
        segments = []
        for turn in turns:
            for chunk in mixer.split_for_tts(turn.text, chunk_cap):
                host = hosts[turn.host_index] if isinstance(turn.host_index, int) and turn.host_index < len(hosts) else hosts[0]
                segments.append(
                    {
                        "text": chunk,
                        "host_index": turn.host_index,
                        "line_no": turn.line_no,
                        "voice": host.voice,
                        "clone": host.clone,
                        "clone_tau": host.clone_tau,
                        # Per-turn prosody jitter, deterministic per turn so a
                        # re-render is the same episode. A host who reads every
                        # line at exactly the same pace is the giveaway that
                        # nobody was in the room.
                        "speed": _podcast_speed(host, len(segments)),
                    }
                )

    if len(segments) > 200:
        # talk_voices refuses an order over MAX_LINES outright, so the Breeze
        # path says that ceiling instead of letting the engine reject it.
        if engine == "breeze" and not pre_rendered:
            return (
                jsonify(
                    {
                        "error": (
                            f"{len(segments)} lines is more than Breeze TTS 2 will synthesize in one order "
                            f"({mixer.BREEZE_MAX_LINES}); split the episode or render it in Kokoro fast mode"
                        )
                    }
                ),
                400,
            )
        return jsonify({"error": f"{len(segments)} turns is more than this mixer will do in one request (200)"}), 400

    # Resolve every knob now, before a single TTS request goes out. Validating
    # after synthesis would burn a 30-minute render and then throw it away.
    try:
        bed_key = str(data.get("bed_key") or "")
        duck_db_v = _num("duck_db", mixer.DEFAULT_DUCK_DB)
        edge_fade_v = _num("edge_fade_s", mixer.DEFAULT_EDGE_FADE_S)
        master_v = _num("master_gain", 1.0)
        seed_v = _seed()
        bed_bpm_v, bed_density_v, bed_brightness_v = (
            _num(_k, 0.0) for _k in ("bed_bpm", "bed_density", "bed_brightness")
        )
    except _BadNumber as e:
        return jsonify({"error": f"{e.args[0]} must be a number (got {e.args[1]!r})"}), 400

    # --- speech ----------------------------------------------------------
    synthesized: list[dict[str, Any]] = []
    warnings: list[str] = []
    if pre_rendered:
        # The caller already has the audio; the only thing left to do is mix.
        synthesized = segments
    elif engine == "breeze":
        # One order for the whole episode: talk_voices lays the speakers out
        # across both cards and writes a WAV per line, which is what makes the
        # lifelike path worth its wait. The proxy fronts it so both GPUs are
        # cleared of language models before the engine loads.
        active = [(i, seg) for i, seg in enumerate(segments) if str(seg.get("text") or "").strip()]
        order = mixer.breeze_talk_order(hosts, [seg for _, seg in active])
        for name, spk in order["speakers"].items():
            if not spk.get("how") and not spk.get("ref_b64"):
                return (
                    jsonify(
                        {
                            "error": (
                                f"host {name} has no Breeze TTS 2 voice: give it a 'how' description "
                                "or a saved voice reference, or render in Kokoro fast mode"
                            )
                        }
                    ),
                    400,
                )
        proxy = _find_proxy_url()
        if proxy is None:
            return (
                jsonify(
                    {
                        "error": (
                            "Breeze TTS 2 needs the proxy (/v1/audio/talk) to free both GPUs first, "
                            "but no proxy is reachable; use Kokoro fast mode"
                        )
                    }
                ),
                502,
            )
        try:
            with httpx.Client(timeout=900.0) as client:
                resp = client.post(f"{proxy}/v1/audio/talk", json=order)
                if resp.status_code != 200:
                    detail = ""
                    try:
                        detail = str(resp.json().get("error") or "")[:200]
                    except Exception:
                        detail = resp.text[:200]
                    return jsonify({"error": f"Breeze TTS 2 rejected the order: {detail}"}), 502
                body = resp.json()
            lines = body.get("lines") if isinstance(body, dict) else None
            lines = list(lines or [])
            if len(lines) != len(active):
                return (
                    jsonify({"error": f"Breeze TTS 2 returned {len(lines)} lines for {len(active)} asked"}),
                    502,
                )
            for pos, (_orig_i, seg) in enumerate(active):
                audio_b64 = lines[pos].get("audio_b64") if isinstance(lines[pos], dict) else None
                if not audio_b64:
                    return jsonify({"error": f"Breeze TTS 2 line {pos + 1} produced no audio"}), 502
                synthesized.append(
                    {
                        "wav": _b64.b64decode(audio_b64),
                        "host_index": seg.get("host_index"),
                        "text": seg.get("text", ""),
                        "line_no": seg.get("line_no"),
                        "speed": seg.get("speed"),
                    }
                )
        except Exception as e:
            return jsonify({"error": f"Breeze TTS 2 unreachable: {e}"}), 502
    else:
        # Kokoro fast mode: each turn is a separate request. The audio-server
        # caps a request at 4000 characters of input text and synthesises
        # sentence by sentence anyway, so one long request is not faster and
        # is more likely to be refused.
        try:
            with httpx.Client(timeout=600.0) as client:
                for seg in segments:
                    payload: dict[str, Any] = {
                        "text": seg["text"],
                        "voice": seg.get("voice") or hosts[0].voice,
                        "speed": float(seg.get("speed") or 1.0),
                    }
                    if seg.get("clone"):
                        payload["clone"] = seg["clone"]
                        payload["clone_tau"] = float(seg.get("clone_tau") or 0.3)
                    resp = client.post(f"{AUDIO_SERVER_URL}/api/tts", json=payload)
                    if resp.status_code != 200:
                        detail = ""
                        try:
                            detail = str(resp.json().get("error") or "")[:200]
                        except Exception:
                            detail = resp.text[:200]
                        return (
                            jsonify(
                                {
                                    "error": f"audio-server rejected turn {len(synthesized) + 1}: {detail}",
                                    "turns_done": len(synthesized),
                                    "turns_total": len(segments),
                                }
                            ),
                            502,
                        )
                    body = resp.json()
                    audio_b64 = body.get("audio_b64")
                    if not audio_b64:
                        return jsonify({"error": f"turn {len(synthesized) + 1} produced no audio"}), 502
                    synthesized.append(
                        {
                            "wav": _b64.b64decode(audio_b64),
                            "host_index": seg.get("host_index"),
                            "text": seg.get("text", ""),
                            "line_no": seg.get("line_no"),
                            "speed": seg.get("speed"),
                        }
                    )
        except Exception as e:
            return jsonify({"error": f"audio-server unreachable: {e}", "turns_done": len(synthesized)}), 502

    # --- bed -------------------------------------------------------------
    # Size the synthesized bed to the speech so a short episode does not get
    # a ten-second loop repeated twice. The floor keeps a very short episode
    # from getting a one-second bed, which would loop audibly; the crossfade
    # in the mixer is what makes a long episode's repeats seamless.
    speech_seconds = 0.0
    for seg in synthesized:
        try:
            samples, sr = mixer.decode_wav(seg["wav"])
            speech_seconds += samples.size / max(1, sr)
        except Exception:
            pass

    bed_preset_id = str(data.get("bed_preset") or "ambient_warm")
    bed = None
    sting_prompt = str(data.get("sting_prompt") or "").strip()
    if sting_prompt:
        # MusicGen: short, in-distribution, and exactly what it is good at.
        try:
            with httpx.Client(timeout=900.0) as client:
                resp = client.post(
                    f"{AUDIO_SERVER_URL}/api/music",
                    json={"prompt": sting_prompt[:500], "duration_s": int(data.get("sting_seconds") or 10)},
                )
                if resp.status_code == 200:
                    body = resp.json()
                    bed = mixer.resample_musicgen_sting(_b64.b64decode(body["audio_b64"]))
                    bed_preset_id = f"sting:{sting_prompt[:40]}"
                    meta = body.get("meta") or {}
                    want, got = meta.get("requested_duration_s"), meta.get("duration_s")
                    if want is not None and got is not None and float(got) < float(want) - 0.5:
                        warnings.append(
                            f"MusicGen returned {float(got):.1f}s of the {float(want):.0f}s asked for: "
                            "its 30 s training window is a hard ceiling, so the sting loops instead."
                        )
                else:
                    warnings.append("the theme sting was skipped: MusicGen is not available")
        except Exception as e:
            warnings.append(f"the theme sting was skipped: {e}")
    else:
        cfg = mixer.bed_preset(bed_preset_id)
        bed = mixer.synthesize_bed(
            duration_s=max(10.0, speech_seconds + 4.0),
            key=bed_key or str(cfg["key"]),
            bpm=bed_bpm_v if data.get("bed_bpm") is not None else float(cfg["bpm"]),
            density=bed_density_v if data.get("bed_density") is not None else float(cfg["density"]),
            brightness=bed_brightness_v if data.get("bed_brightness") is not None else float(cfg["brightness"]),
            mood=str(cfg.get("mood", "warm")),
            seed=seed_v,
        )

    result = mixer.mix_podcast(
        synthesized,
        hosts,
        bed=bed,
        duck_db=duck_db_v,
        edge_fade_s=edge_fade_v,
        bed_preset_id=bed_preset_id,
        # `is not None`, not `or`: 0 is a legitimate gain and used to come
        # through as 1.0, so asking for silence gave a full-level render.
        master_gain=master_v,
        seed=seed_v,
    )
    warnings.extend(result.warnings)

    payload: dict[str, Any] = {"ok": True, **result.to_dict(), "warnings": warnings}
    if not data.get("return_data_uri"):
        payload["wav_b64"] = _b64.b64encode(result.wav).decode("ascii")
    else:
        payload["data_uri"] = mixer.mix_to_data_uri(result.wav)
    return jsonify(payload)


def _podcast_speed(host, index: int) -> float:
    """Per-turn speaking rate, deterministic in the turn index.

    OpenVoice's source embedding is synthesized at speed 1.0 regardless of
    what the caller asked for, so a clone keeps a steady reference while the
    un-cloned voice varies; either way a reader who never changes pace sounds
    synthetic.
    """
    if not host.speed_jitter:
        return round(float(host.speed), 3)
    # A cheap deterministic triangle wave, not random: same episode every render.
    phase = (index * 0.37) % 1.0
    tri = 1.0 - 4.0 * abs(phase - 0.5)
    return round(float(host.speed) + host.speed_jitter * tri, 3)


@app.route("/api/sd/unload", methods=["POST"])
def unload_sd_model_api():
    """Request sd-proxy to unload its active model."""
    import httpx

    try:
        with httpx.Client(timeout=5.0) as client:
            resp = client.post(f"{PROXY_URL}/admin/sd/unload", headers=get_proxy_headers())
            return jsonify(resp.json()), resp.status_code
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/sd/health", methods=["GET"])
def sd_health_api():
    """Proxy sd-server health/active-model info from the proxy."""
    import httpx

    try:
        with httpx.Client(timeout=5.0) as client:
            resp = client.get(f"{PROXY_URL}/admin/sd/health", headers=get_proxy_headers())
            return jsonify(resp.json()), resp.status_code
    except Exception as e:
        return jsonify({"error": str(e), "online": False}), 500


@app.route("/api/sd/models", methods=["GET"])
def sd_models_api():
    """List locally available Stable Diffusion / image models."""
    import httpx

    try:
        with httpx.Client(timeout=5.0) as client:
            resp = client.get(f"{PROXY_URL}/v1/images/models", headers=get_proxy_headers())
            return jsonify(resp.json()), resp.status_code
    except Exception as e:
        return jsonify({"error": str(e), "data": []}), 500


@app.route("/api/sd/capabilities", methods=["GET"])
def sd_capabilities_api():
    """Samplers, schedulers, upscalers and LoRAs the loaded image model supports.

    The Image Studio builds its advanced controls from this so it only offers
    options the running stable-diffusion.cpp build actually has.
    """
    import httpx

    try:
        with httpx.Client(timeout=5.0) as client:
            resp = client.get(f"{PROXY_URL}/v1/images/capabilities", headers=get_proxy_headers())
            return jsonify(resp.json()), resp.status_code
    except Exception as e:
        return jsonify({"error": str(e), "native": False}), 503


@app.route("/api/sd/loras", methods=["GET", "POST"])
def sd_loras_api():
    """The add-ons (LoRAs) there are for a picture model, or download one from Hugging Face."""
    import httpx

    url = f"{PROXY_URL}/v1/images/loras"
    try:
        with httpx.Client(timeout=httpx.Timeout(1800.0 if request.method == "POST" else 10.0, connect=10.0)) as client:
            if request.method == "POST":
                resp = client.post(url, json=request.get_json(silent=True) or {}, headers=get_proxy_headers())
            else:
                resp = client.get(url, params={"model": request.args.get("model", "")}, headers=get_proxy_headers())
            return jsonify(resp.json()), resp.status_code
    except Exception as e:
        return jsonify({"error": str(e)}), 503


@app.route("/api/sd/presets", methods=["GET"])
def sd_presets_api():
    """Fetch presets for realistic photo editing and flyer text generation."""
    import httpx

    try:
        with httpx.Client(timeout=5.0) as client:
            resp = client.get(f"{PROXY_URL}/v1/images/presets", headers=get_proxy_headers())
            return jsonify(resp.json()), resp.status_code
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/sd/edit-recipes", methods=["GET"])
def sd_edit_recipes_api():
    """What you can change in a photo, and what the current model supports.

    The dashboard's photo editor renders its controls from this instead of
    naming a model, which is what used to make the feature feel broken on
    anything but one engine. `model` is optional so the panel can draw itself
    before a model is chosen; the proxy then reports references as unavailable
    rather than the UI refusing to offer them.
    """
    import httpx

    model = (request.args.get("model") or "").strip()
    try:
        with httpx.Client(timeout=10.0) as client:
            resp = client.get(
                f"{PROXY_URL}/v1/images/edit-recipes",
                params={"model": model} if model else None,
                headers=get_proxy_headers(),
            )
            payload = resp.json()
            # Surface the upstream body verbatim; the proxy's recipe validation
            # messages are what the user needs, and a proxy that is down should
            # say so rather than return an empty catalogue that looks like
            # "this build has no edits".
            return jsonify(payload), resp.status_code
    except Exception as e:
        return jsonify({"error": str(e), "recipes": []}), 500


@app.route("/api/sd/load", methods=["POST"])
def sd_load_api():
    """Load a Stable Diffusion model into the sd-server backend (no generation)."""
    import httpx

    data = request.get_json() or {}
    try:
        with httpx.Client(timeout=120.0) as client:
            resp = client.post(f"{PROXY_URL}/v1/images/models/load", json=data, headers=get_proxy_headers())
            return jsonify(resp.json()), resp.status_code
    except Exception as e:
        return jsonify({"error": str(e)}), 500


def _detail(picture, box: tuple[int, int, int, int]) -> float:
    """The share of a part of the picture that is edges: writing and objects score high, sky and walls low."""
    from PIL import ImageFilter

    # The outermost pixels are left out: the filter copies them unchanged, which would count as edges.
    edges = picture.crop(box).convert("L").filter(ImageFilter.FIND_EDGES)
    edges = edges.crop((1, 1, edges.width - 1, edges.height - 1))
    return sum(edges.histogram()[40:]) / max(1, edges.width * edges.height)


def _on_a_strip_below(picture, code, label: str):
    """The picture with a strip in its own colour underneath that holds the code and large words beside it."""
    from PIL import Image, ImageDraw, ImageFont, ImageStat

    width, height = picture.size
    foot = picture.crop((0, height - max(1, height // 40), width, height))
    colour = tuple(round(c) for c in ImageStat.Stat(foot).median)
    ink = "white" if sum(c * w for c, w in zip(colour, (0.299, 0.587, 0.114), strict=True)) < 140 else (15, 23, 42)
    gap = round(min(width, height) * 0.03)
    out = Image.new("RGB", (width, height + code.height + 2 * gap), colour)
    out.paste(picture, (0, 0))
    room = width - code.width - 3 * gap
    size = max(14, code.height // 3)
    font = ImageFont.load_default(size=size)
    while label and size > 12 and font.getlength(label) > room:
        size -= 1
        font = ImageFont.load_default(size=size)
    words = round(font.getlength(label)) if label else 0
    x = (width - code.width - (words + gap if label else 0)) // 2
    if label:
        ImageDraw.Draw(out).text((x, height + gap + code.height // 2), label, fill=ink, anchor="lm", font=font)
        x += words + gap
    corners = Image.new("L", code.size, 0)
    ImageDraw.Draw(corners).rounded_rectangle((0, 0, code.width - 1, code.height - 1), radius=code.width // 20, fill=255)
    out.paste(code, (x, height + gap), corners)
    return out


# Above this share of edges a corner holds something that must not be covered.
_BUSY_CORNER = 0.03


def embed_qr_code_onto_image(b64_image_str: str, qr_text: str, position: str = "auto", label: str = "SCAN ME") -> str:
    """Put a scannable QR code on the picture; raises ValueError when that is not possible.

    ``auto`` takes the emptiest corner, and when every corner holds something the picture
    gets a strip underneath: a code over the date or the address spoils the flyer.
    """
    import base64
    from io import BytesIO

    import qrcode
    from PIL import Image, ImageDraw, ImageFont

    base_img = Image.open(BytesIO(base64.b64decode(b64_image_str))).convert("RGB")
    bw, bh = base_img.size

    qr = qrcode.QRCode(version=None, error_correction=qrcode.constants.ERROR_CORRECT_M, box_size=1, border=4)
    qr.add_data(qr_text)
    try:
        qr.make(fit=True)
    except Exception as exc:  # DataOverflowError, and ValueError in some versions of the library
        raise ValueError("the text is too long for a QR code") from exc
    # Every module is a whole number of pixels and at least 4 wide. A code squeezed to a fixed width has
    # blurred modules, and a long address became too fine for a phone to read.
    side = qr.modules_count + 2 * qr.border
    module = max(4, round(min(bw, bh) * 0.22 / side))
    if side * module > min(bw, bh) * 0.6:
        raise ValueError("the text is too long for a QR code on a picture of this size")
    qr_img = qr.make_image(fill_color="black", back_color="white").convert("RGB")
    code = qr_img.resize((side * module, side * module), Image.Resampling.NEAREST)

    label = (label or "").strip()
    size = max(14, round(code.width * 0.13))
    font = ImageFont.load_default(size=size)
    while label and size > 9 and font.getlength(label) > code.width - 2 * module:
        size -= 1
        font = ImageFont.load_default(size=size)
    text_h = round(size * 1.5) if label else 0
    card = Image.new("RGB", (code.width, code.height + text_h), "white")
    card.paste(code, (0, 0))
    if label:
        # The code's own white border already leaves room above the text.
        ImageDraw.Draw(card).text((card.width // 2, code.height - module + text_h // 2 - size // 4), label,
                                  fill=(15, 23, 42), anchor="mm", font=font)
    corners = Image.new("L", card.size, 0)
    ImageDraw.Draw(corners).rounded_rectangle((0, 0, card.width - 1, card.height - 1), radius=2 * module, fill=255)

    margin = round(min(bw, bh) * 0.035)

    def corner(name: str) -> tuple[int, int]:
        x = {"left": margin, "center": (bw - card.width) // 2}.get(name.rpartition("_")[2], bw - card.width - margin)
        return x, margin if name.startswith("top") else bh - card.height - margin

    if position == "auto":
        detail = {}
        for name in ("bottom_right", "bottom_left", "top_right", "top_left"):
            x, y = corner(name)
            detail[name] = _detail(base_img, (x, y, x + card.width, y + card.height))
        position = min(detail, key=detail.__getitem__)
        if detail[position] > _BUSY_CORNER:
            position = "below"
    if position == "below":
        base_img = _on_a_strip_below(base_img, code, label)
    else:
        base_img.paste(card, corner(position), corners)

    buf = BytesIO()
    base_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _with_qr_codes(answer: dict, qr_text: str, position: str, label: str) -> dict:
    """The finished pictures with the code on them. A failure keeps the picture and says so in ``qr_error``."""
    for item in answer.get("data") or []:
        if "b64_json" in item:
            try:
                item["b64_json"] = embed_qr_code_onto_image(
                    item["b64_json"], qr_text, position=position, label=label
                )
            except Exception as exc:
                app.logger.warning("QR code not added: %s", exc)
                answer["qr_error"] = f"The QR code could not be added: {exc}"
    return answer


@app.route("/api/stop/<name>", methods=["POST"])
def stop_api(name: str):
    """The Stop button, or the page being closed: end the request sent with this name in ``X-Stop-Name``."""
    import httpx

    if not re.fullmatch(r"[A-Za-z0-9-]{8,100}", name):
        return jsonify({"error": "Not a name of a request."}), 400
    try:
        resp = httpx.post(f"{PROXY_URL}/admin/stop/{name}", headers=get_proxy_headers(), timeout=10.0)
        return jsonify(resp.json()), resp.status_code
    except Exception as e:
        return jsonify({"error": f"It could not be stopped: {e}"}), 502


@app.route("/api/sd/generate", methods=["POST"])
def sd_generate_api():
    """Forward an image generation request to the proxy (auto-loads SD model and embeds QR code if requested)."""
    import httpx

    data = request.get_json() or {}
    qr_text = data.pop("qr_text", None) or data.pop("qr_url", None)
    qr_position = data.pop("qr_position", "") or "auto"
    qr_label = data.pop("qr_label", "SCAN ME")

    try:
        # Qwen image gen on the 4060 can exceed 10 minutes under load.
        with httpx.Client(timeout=httpx.Timeout(1800.0, connect=30.0)) as client:
            resp = client.post(f"{PROXY_URL}/v1/images/generations", json=data, headers=get_proxy_headers())
            if resp.status_code == 200 and qr_text:
                return jsonify(_with_qr_codes(resp.json(), qr_text, qr_position, qr_label)), 200
            return jsonify(resp.json()), resp.status_code
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/companions", methods=["GET"])
def list_companions():
    """List companion model files (VAE / LLM / CLIP / T5XXL) available for SD models."""
    dirs = [
        os.path.join(os.environ.get("ROUTER_MODELS_DIR", "/router-models"), "companions"),
        os.path.join(os.environ.get("MODELS_DIR", "/models"), "companions"),
        "/models/companions",
        "/router-models/companions",
    ]
    found = []
    for d in dirs:
        if os.path.isdir(d):
            for fn in sorted(os.listdir(d)):
                if fn.lower().endswith((".gguf", ".safetensors")) and fn not in found:
                    found.append(fn)
    return jsonify({"companions": found})


@app.route("/api/sd/edit", methods=["POST"])
def sd_edit_api():
    """Forward a multipart image-edit request to the proxy (auto-loads SD model and embeds QR code if requested)."""
    import httpx

    try:
        data = {}
        for key in request.form:
            vals = request.form.getlist(key)
            data[key] = vals[0] if len(vals) == 1 else vals

        # Collect every uploaded part (multi-image edits send image[] repeats).
        file_parts: list = []
        for key in request.files:
            for f in request.files.getlist(key):
                if not f or not getattr(f, "filename", None):
                    continue
                content = f.read()
                if not content:
                    continue
                file_parts.append(
                    (
                        key,
                        (
                            f.filename,
                            content,
                            f.mimetype or "application/octet-stream",
                        ),
                    )
                )
        files = file_parts if file_parts else {}

        qr_text = data.pop("qr_text", None) or data.pop("qr_url", None)
        qr_position = data.pop("qr_position", "") or "auto"
        qr_label = data.pop("qr_label", "SCAN ME")

        # Multi-image Qwen edits can run 15+ minutes on the 4060.
        with httpx.Client(timeout=httpx.Timeout(1800.0, connect=30.0)) as client:
            resp = client.post(f"{PROXY_URL}/v1/images/edits", data=data, files=files, headers=get_proxy_headers())
            if resp.status_code == 200 and qr_text:
                return jsonify(_with_qr_codes(resp.json(), qr_text, qr_position, qr_label)), 200
            return jsonify(resp.json()), resp.status_code
    except Exception as e:
        return jsonify({"error": str(e)}), 500


OCR_MAX_PAGES = int(os.getenv("OCR_MAX_PAGES", "20") or 20)
_OCR_SCHEMA = {
    "type": "object",
    "properties": {key: {"type": "string"} for key in ("full_text", "headline", "subtext", "badge")},
    "required": ["full_text", "headline", "subtext", "badge"],
}


def _ocr_fields(raw_text: str) -> dict[str, str]:
    """The four fields from a model's answer; an answer in any other form counts as the full text."""
    match = re.search(r"\{.*\}", raw_text, re.DOTALL)
    try:
        parsed = json.loads(match.group(0)) if match else None
    except ValueError:
        parsed = None
    if not isinstance(parsed, dict):
        parsed = {"full_text": raw_text}
    return {key: str(parsed.get(key) or "").strip() for key in ("full_text", "headline", "subtext", "badge")}


#: A reader may first have to wait for a picture that is being drawn on the same cards.
_VISION_WAIT = 900.0


@app.route("/api/vision/ocr", methods=["POST"])
def vision_ocr_api():
    """Extract text and document structure (headlines, subtext, badges) using Qwen2.5-VL vision model."""
    import base64
    from io import BytesIO

    import httpx
    from PIL import Image, ImageOps

    try:
        if "file" not in request.files and "image" not in request.files:
            return jsonify({"error": "No file uploaded"}), 400

        file_obj = request.files.get("file") or request.files.get("image")
        filename = file_obj.filename.lower()
        file_bytes = file_obj.read()

        def for_the_model(img):
            # Small print is lost below this size; the model reads up to it without shrinking again.
            img = img.convert("RGB")
            img.thumbnail((1600, 1600))
            buf = BytesIO()
            img.save(buf, format="JPEG", quality=92)
            return base64.b64encode(buf.getvalue()).decode("utf-8")

        pages_left_out = 0
        if filename.endswith(".pdf"):
            try:
                import fitz  # PyMuPDF

                doc = fitz.open(stream=file_bytes, filetype="pdf")
                pages = []
                for number in range(min(len(doc), OCR_MAX_PAGES)):
                    pix = doc.load_page(number).get_pixmap(dpi=150)
                    pages.append(for_the_model(Image.frombytes("RGB", (pix.width, pix.height), pix.samples)))
                pages_left_out = max(0, len(doc) - OCR_MAX_PAGES)
            except Exception as pdf_err:
                return jsonify({"error": f"PDF processing error: {pdf_err}"}), 400
        else:
            pages = [for_the_model(ImageOps.exif_transpose(Image.open(BytesIO(file_bytes))))]

        prompt = (
            "You are an expert Document AI and OCR vision assistant.\n"
            "Analyze the uploaded image or document and perform text extraction and layout parsing.\n\n"
            "Respond ONLY with a valid JSON object with the following structure:\n"
            "{\n"
            '  "full_text": "Every word from top to bottom, exactly as written, with its line breaks",\n'
            '  "headline": "Main title or headline text found in the image",\n'
            '  "subtext": "Subtitle, body text, or event details",\n'
            '  "badge": "Badge, price tag, or call-to-action text (e.g. 50% OFF, GET TICKETS)"\n'
            "}"
        )

        model = (request.form.get("model") or request.args.get("model", "")).strip()
        if not model:
            return jsonify({"error": "'model' parameter is required"}), 400

        proxy_model = model.replace("--", ":") if ("--" in model and ":" not in model) else model
        with httpx.Client(timeout=_VISION_WAIT) as client:
            read: list[dict] = []
            raw_texts: list[str] = []
            for number, page in enumerate(pages, 1):
                raw_text, error_details = "", ""
                content = [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{page}"}},
                ]
                order = {
                    "model": proxy_model,
                    "messages": [{"role": "user", "content": content}],
                    "max_tokens": 4000,
                    "temperature": 0.1,
                    # Copying words needs no thinking first, and thinking would use up the room.
                    "chat_template_kwargs": {"enable_thinking": False},
                    # The engine then writes nothing but these fields, properly quoted.
                    "response_format": {"type": "json_schema", "json_schema": {
                        "name": "page", "strict": True, "schema": _OCR_SCHEMA}},
                }
                try:
                    # Written until the room was full: it repeats itself (a poster of two words, Dec 2026).
                    # Once more then, this time with a penalty on repeating whole phrases.
                    for more in ({}, {"dry_multiplier": 0.8, "dry_allowed_length": 6, "temperature": 0.3}):
                        resp = client.post(
                            f"{PROXY_URL}/v1/chat/completions", json={**order, **more}, headers=get_proxy_headers(),
                        )
                        if resp.status_code != 200:
                            error_details = f"Vision proxy returned HTTP {resp.status_code}: {resp.text[:200]}"
                            break
                        choice = resp.json()["choices"][0]
                        raw_text = choice["message"]["content"] or ""
                        if choice.get("finish_reason") != "length":
                            break
                except Exception as exc:
                    error_details = str(exc)

                refused = "{" not in raw_text and "not supported" in raw_text.lower()
                if not raw_text or refused:
                    return jsonify({
                        "error": "Vision OCR extraction failed" + (f" on page {number}" if len(pages) > 1 else ""),
                        "details": error_details or "Model produced empty or unsupported response.",
                    }), 502
                raw_texts.append(raw_text)
                read.append(_ocr_fields(raw_text))

        result = {key: next((r[key] for r in read if r[key]), "") for key in ("headline", "subtext", "badge")}
        result["full_text"] = "\n\n".join(r["full_text"] for r in read if r["full_text"])
        answer = {"status": "success", "ocr_result": result, "raw_response": "\n\n".join(raw_texts), "pages": len(pages)}
        if pages_left_out:
            answer["warning"] = f"Only the first {OCR_MAX_PAGES} pages were read; {pages_left_out} more were left out."
        return jsonify(answer)

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/images/text_compose", methods=["POST"])
def text_compose_api():
    """Deterministic text-line editing: erase a horizontal text band and/or
    draw replacement text. Pure PIL/numpy - no diffusion model, pixel-exact.

    Form params: image (file), band ('y0:y1' inclusive), gap_above, gap_below,
    text (omit for erase-only), font, font_size (default: as large as fits),
    color ('r,g,b' or '#rrggbb'), erase (0 keeps the picture behind the text),
    post (none|vintage), output_format (png|jpeg).
    """
    import base64
    from io import BytesIO

    from PIL import Image as PILImage
    from PIL import ImageColor

    try:
        if "image" not in request.files:
            return jsonify({"error": "No image uploaded"}), 400

        file_obj = request.files["image"]
        image = PILImage.open(BytesIO(file_obj.read())).convert("RGB")

        band = (request.form.get("band") or request.args.get("band", "")).strip()
        if not band:
            return jsonify({"error": "'band' parameter is required, format y0:y1 (inclusive)"}), 400
        try:
            y0, y1 = (int(v) for v in band.split(":"))
        except ValueError:
            return jsonify({"error": "'band' must be 'y0:y1' (inclusive)"}), 400

        from imageops import draw_text, fill_band_deterministic

        gap_above = request.form.get("gap_above")
        gap_below = request.form.get("gap_below")
        gap_above = int(gap_above) if gap_above else y0 - 1
        gap_below = int(gap_below) if gap_below else y1 + 1

        keep_picture = (request.form.get("erase") or "1").strip().lower() in ("0", "false", "no")
        result = image if keep_picture else fill_band_deterministic(image, y0, y1 + 1, gap_above, gap_below)
        text = request.form.get("text", "")
        if text:
            color_str = request.form.get("color", "255,255,255")
            color = ImageColor.getrgb(color_str if color_str.startswith("#") else f"rgb({color_str})")[:3]
            font_size = int(request.form.get("font_size") or 0) or None
            result = draw_text(result, text, (y0, y1 + 1), request.form.get("font"), font_size, color)

        post = (request.form.get("post") or "none").strip()
        if post == "vintage":
            import numpy as np

            a = np.asarray(result.convert("RGB")).astype(float)
            sepia = np.array([[0.393, 0.769, 0.189], [0.349, 0.686, 0.168], [0.272, 0.534, 0.131]])
            r = a @ sepia.T
            r[:, :, 0] += 42.0
            r[:, :, 1] = r[:, :, 1] * 0.88 + 18.0
            r[:, :, 2] = r[:, :, 2] * 0.66 - 6.0
            r += np.random.default_rng(7).normal(0.0, 12.0, r.shape)
            r = np.clip(r, 0, 255)
            h, w, _ = r.shape
            yy, xx = np.mgrid[0:h, 0:w]
            d = np.sqrt(((yy - h / 2) / (h / 2)) ** 2 + ((xx - w / 2) / (w / 2)) ** 2)
            r = r * (1.0 - 0.30 * np.clip(d - 0.35, 0, 1) ** 2)[:, :, None]
            result = PILImage.fromarray(np.clip(r, 0, 255).astype("uint8"))

        out_format = (request.form.get("output_format") or "png").lower()
        buf = BytesIO()
        result.save(buf, format="JPEG" if out_format == "jpeg" else "PNG")
        return jsonify(
            {
                "status": "success",
                "image_b64": base64.b64encode(buf.getvalue()).decode("utf-8"),
                "band": [y0, y1],
                "text": text,
                "post": post,
                "width": result.width,
                "height": result.height,
            }
        )
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# --------------------------------------------------------------------------- video studio API routes
@app.route("/api/video/models", methods=["GET"])
def video_models_api():
    """List available video generation models.

    Proxies to the Alpaca proxy's /v1/videos/models endpoint.
    """
    import requests
    try:
        proxy_url = os.getenv("ALPACA_PROXY_URL")
        if not proxy_url:
            return jsonify({"error": "ALPACA_PROXY_URL environment variable is not set"}), 500
        proxy_url = proxy_url.strip()
        if not proxy_url:
            return jsonify({"error": "ALPACA_PROXY_URL environment variable is empty"}), 500
        resp = requests.get(f"{proxy_url}/v1/videos/models", timeout=5)
        if resp.status_code == 200:
            return jsonify(resp.json())
        return jsonify({"error": "Failed to fetch video models"}), resp.status_code
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/video/capabilities", methods=["GET"])
def video_capabilities_api():
    """Report video generation capabilities.

    Proxies to the Alpaca proxy's /v1/videos/capabilities endpoint.
    """
    import requests
    try:
        proxy_url = os.getenv("ALPACA_PROXY_URL")
        if not proxy_url:
            return jsonify({"error": "ALPACA_PROXY_URL environment variable is not set"}), 500
        proxy_url = proxy_url.strip()
        if not proxy_url:
            return jsonify({"error": "ALPACA_PROXY_URL environment variable is empty"}), 500
        resp = requests.get(f"{proxy_url}/v1/videos/capabilities", timeout=5)
        if resp.status_code == 200:
            return jsonify(resp.json())
        return jsonify({"error": "Failed to fetch video capabilities"}), resp.status_code
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/video/workflows", methods=["GET"])
def video_workflows_api():
    """List the named AI Video workflows available to the video studio."""
    try:
        from web.video_workflows import DEFAULT_VIDEO_WORKFLOW, list_video_workflows
    except ImportError:
        from video_workflows import DEFAULT_VIDEO_WORKFLOW, list_video_workflows
    return jsonify({"workflows": list_video_workflows(), "default": DEFAULT_VIDEO_WORKFLOW})


@app.route("/api/video/generate", methods=["POST"])
def video_generate_api():
    """Generate video or GIF via the Alpaca proxy.

    Supports text-to-video, reference-image motion, and AI motion stitching
    from ordered keyframes. Output format can be video or GIF.
    """

    import requests

    try:
        payload = request.get_json(force=True) or {}
        workflow_id = str(payload.get("workflow") or "").strip()
        workflow = None
        if workflow_id:
            try:
                from web.video_workflows import get_video_workflow
            except ImportError:
                from video_workflows import get_video_workflow
            workflow = get_video_workflow(workflow_id)
            if workflow is None:
                return jsonify({"error": f"Unknown video workflow: {workflow_id}"}), 400

        def _value(name, fallback):
            raw = payload.get(name)
            if raw is None or raw == "":
                if workflow is not None and name in workflow:
                    return workflow[name]
                return fallback
            return raw

        output_format = _value("output_format", "video")
        model = payload.get("model", "")

        # Extract parameters from payload
        init_image = payload.get("init_image")
        end_image = payload.get("end_image")
        frames = _value("frames", 30)
        fps = _value("fps", 8)
        size = payload.get("size")
        seed = payload.get("seed", "")
        temporal_tiling = _value("temporal_tiling", 0)
        quality = str(_value("quality", "") or "").strip().lower()
        with_audio = bool(_value("with_audio", False))
        raw_mode = str(_value("mode", "") or "").strip().lower()
        if raw_mode in ("ai-video", "reference"):
            video_mode = "reference"
        elif raw_mode in ("stitch", "keyframes") or (not raw_mode and payload.get("keyframes")):
            video_mode = "keyframes"
        else:
            video_mode = ""

        # Build JSON payload for the proxy
        # Forward as JSON (proxy parses via await request.json(), not multipart)
        json_payload = {
            "model": model,
            "prompt": payload.get("prompt", ""),
            "output_format": output_format,
            "frames": frames,
            "fps": fps,
            "seed": seed if seed else "",
            "temporal_tiling": temporal_tiling,
        }
        if size is not None:
            json_payload["size"] = size
        if quality:
            json_payload["quality"] = quality
        if with_audio:
            json_payload["with_audio"] = True
        ref_images = payload.get("ref_images", [])
        if ref_images:
            json_payload["ref_images"] = ref_images
        if init_image is not None:
            json_payload["init_image"] = init_image
        if end_image is not None:
            json_payload["end_image"] = end_image
        keyframes = payload.get("keyframes", [])
        if keyframes:
            json_payload["keyframes"] = keyframes
        ref_audios = payload.get("ref_audios", [])
        if ref_audios:
            json_payload["ref_audios"] = ref_audios
        lora = payload.get("lora")
        if lora:
            json_payload["lora"] = lora
        if video_mode:
            json_payload["mode"] = video_mode
        for extra in ("audio_prompt", "negative_prompt"):
            extra_value = payload.get(extra)
            if extra_value not in (None, ""):
                json_payload[extra] = extra_value
        duration_seconds = payload.get("duration_seconds")
        if duration_seconds not in (None, ""):
            json_payload["duration_seconds"] = duration_seconds
        if payload.get("ephemeral") is True:
            json_payload["ephemeral"] = True

        proxy_url = os.getenv("ALPACA_PROXY_URL")
        if not proxy_url:
            return jsonify({"error": "ALPACA_PROXY_URL environment variable is not set"}), 500
        proxy_url = proxy_url.strip()
        if not proxy_url:
            return jsonify({"error": "ALPACA_PROXY_URL environment variable is empty"}), 500
        resp = requests.post(
            f"{proxy_url}/v1/videos/generations",
            json=json_payload,
            timeout=300,
            headers={"X-Beloved-Request": "1"},
        )
        return jsonify(resp.json()), resp.status_code
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# --------------------------------------------------------------------------- saved video clips storage
# Same directory the proxy writes finished clips into (alpaca-proxy.py
# video_clips_dir): DATA_DIR/video_clips. Both containers mount ./data at
# /app/data with WORKDIR /app, so the dashboard and the proxy share one
# clips store and the saved-clips gallery can serve what the proxy saved.
VIDEO_CLIPS_DIR = Path(os.getenv("DATA_DIR", "data")) / "video_clips"

def _safe_clip_path(filename: str) -> Path | None:
    """Validate and return a safe clip path, or None if unsafe.

    The extension survives sanitising (clips are named ``stem-id.mp4``), while
    separators, dots-only names and anything resolving outside the clips
    directory are rejected. The base is resolved first so a relative DATA_DIR
    still matches the absolute candidate.
    """
    if not filename or "\x00" in filename or "/" in filename or "\\" in filename:
        return None
    safe_name = re.sub(r"[^a-zA-Z0-9_.-]", "", filename)
    if not safe_name or safe_name.startswith(".") or ".." in safe_name:
        return None
    base = VIDEO_CLIPS_DIR.resolve()
    target = (base / safe_name).resolve()
    if target.parent != base or not target.is_file():
        return None
    return target

@app.route("/api/video/clips", methods=["GET"])
def video_clips_list():
    """List all saved video clips."""
    clips = []
    try:
        VIDEO_CLIPS_DIR.mkdir(parents=True, exist_ok=True)
        for p in sorted(VIDEO_CLIPS_DIR.iterdir()):
            if p.is_file() and p.suffix in (".mp4", ".webm", ".gif"):
                clips.append({"filename": p.name, "url": f"/api/video/clips/{p.name}", "size": p.stat().st_size})
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    return jsonify({"clips": clips})

@app.route("/api/video/clips/<filename>", methods=["GET", "DELETE"])
def video_clip_serve_delete(filename):
    """Serve or delete a saved video clip."""
    target = _safe_clip_path(filename)
    if target is None or not target.exists():
        return jsonify({"error": "Clip not found"}), 404
    if request.method == "DELETE":
        try:
            target.unlink()
            return jsonify({"deleted": True})
        except Exception as e:
            return jsonify({"error": str(e)}), 500
    # Serve the clip inline by default so <video>/ can render it; use
    # ?download=1 to force a download (Content-Disposition: attachment).
    mime, _ = mimetypes.guess_type(str(target))
    if mime is None:
        mime = "application/octet-stream"
    try:
        with open(target, "rb") as f:
            data = f.read()
        download = request.args.get("download", "0") == "1"
        headers = {}
        if download:
            headers["Content-Disposition"] = f'attachment; filename="{filename}"'
        return Response(data, mimetype=mime, headers=headers)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ═══════════════════════════════ IMAGE ANIMATION ═══════════════════════════════
# Seeding does not animate. A still image model has no temporal state, so the
# same prompt at two seeds gives two unrelated pictures - not two frames of one
# moving thing. Motion therefore has to come from the program, not from the
# sampler. imageanim takes one or more stills and renders the movement between
# them; nothing in this section touches a diffusion model, so there is no VRAM
# cost and no queue behind sd-server.
#
# Like imageops.py, this is Pillow + numpy with no ffmpeg on purpose: web/ is
# bind-mounted read-only, so it ships with a restart rather than a rebuild of the
# image. The alternative second route - frame N is an image *edit* of frame N-1,
# so the model authors the motion - is what produces the pre-rendered frames the
# `sprite` kind consumes.

_ANIM_KINDS = ("ken_burns", "parallax", "crossfade", "sprite")
_ANIM_MAX_DIM = 2048
_ANIM_MAX_FRAMES = 240
# ~450 MB of RGB buffers at peak. llama-server, sd-server and the dashboard
# already share this box, and an uncapped frames x size request reaches 3 GB -
# so the budget is checked before any frame is rendered, not after.
_ANIM_MAX_TOTAL_PIXELS = 150_000_000


def _anim_num(source: Mapping[str, Any], key: str, default: float) -> float:
    """Coerce one animation knob, naming the field when it is not a number.

    A bare float() on a string raises ValueError, and with no app-level error
    handler that becomes an HTML 500 - so a typo in `frames` used to be an opaque
    failure rather than a 400 naming the field.
    """
    raw = source.get(key)
    if raw is None or raw == "":
        return float(default)
    try:
        return float(raw)
    except (TypeError, ValueError):
        raise _BadNumber(key, raw) from None


def _anim_int(source: Mapping[str, Any], key: str, default: int) -> int:
    value = _anim_num(source, key, default)
    if value != int(value):
        raise _BadNumber(key, value)
    return int(value)


def _anim_size(source: Mapping[str, Any]) -> tuple[int, int]:
    """Parse "WxH", "W" (square) or [w, h]."""
    raw = source.get("size")
    if raw is None or raw == "":
        width = _anim_int(source, "width", 768)
        height = _anim_int(source, "height", 768)
    elif isinstance(raw, (list, tuple)) and len(raw) == 2:
        width, height = int(raw[0]), int(raw[1])
    else:
        text = str(raw).lower().replace(" ", "")
        parts = text.split("x")
        # Name the field, not the raw ValueError: float() on "abc" says
        # "could not convert string to float", which does not tell the person
        # driving the panel which box to fix.
        try:
            if len(parts) == 1:
                width = height = int(float(parts[0]))
            elif len(parts) == 2:
                width, height = int(float(parts[0])), int(float(parts[1]))
            else:
                raise _BadNumber("size", raw)
        except (TypeError, ValueError) as e:
            raise _BadNumber("size", raw) from e
    return width, height


@app.route("/api/image/animate", methods=["GET"])
def image_animate_status():
    """What this endpoint will accept, so the panel offers only what it can do."""
    import imageanim

    return jsonify(
        {
            "kinds": [
                {
                    "id": "ken_burns",
                    "label": "Slow push (Ken Burns)",
                    "note": "One still. Code moves the camera. The default, and the safest.",
                    "needs_images": 1,
                },
                {
                    "id": "parallax",
                    "label": "Parallax drift",
                    "note": "One still. The camera glides sideways; near things move further than far ones.",
                    "needs_images": 1,
                },
                {
                    "id": "crossfade",
                    "label": "Crossfade",
                    "note": "Two or more stills, dissolved into each other.",
                    "needs_images": 2,
                },
                {
                    "id": "sprite",
                    "label": "Sprite sheet",
                    "note": "One sheet cut into a flipbook - the input for an image-edit chain.",
                    "needs_images": 1,
                },
            ],
            "formats": ["webp", "gif"],
            "default_format": "webp",
            "note_format": (
                "WebP is the default: same frames measured 2.6 KB against 19.8 KB for GIF, "
                "and it stays sharp where GIF is limited to 256 colours."
            ),
            "defaults": {
                "size": "auto",
                "frames": 96,
                "duration_ms": imageanim.DEFAULT_DURATION_MS,
                "zoom_from": 1.0,
                "zoom_to": 1.18,
                "pan_x": 0.0,
                "pan_y": 0.0,
                "parallax": 0.035,
                "quality": 90,
            },
            "limits": {
                "max_dimension": _ANIM_MAX_DIM,
                "max_frames": _ANIM_MAX_FRAMES,
                "max_total_pixels": _ANIM_MAX_TOTAL_PIXELS,
            },
        }
    )


@app.route("/api/image/animate", methods=["POST"])
def image_animate_render():
    """Render an animation from one or more stills.

    Sources, in any combination: ``image`` (one uploaded file), ``images``
    (several), ``artifact`` (a filename already in data/artifacts), or
    ``artifact_b64`` (a data URI or bare base64, which is how the Image Studio
    gallery hands over an image it is already holding in memory).

    Everything is validated before the first frame is rendered, so a rejected
    request costs nothing.
    """
    import base64
    import time as _time
    from io import BytesIO

    from PIL import Image as _PILImage
    from PIL import UnidentifiedImageError as _UnidentifiedImageError

    import imageanim

    # Parameters may arrive in the body (the dashboard posts FormData) or in the
    # query string (how curl and a browser link do it). The body wins on a
    # conflict because it is the more specific statement, but the query string is
    # consulted for anything the body left out -- otherwise `?frames=8` is
    # accepted and then silently ignored, and the caller gets the defaults with
    # no indication that their request was not honoured.
    body_source: Mapping[str, Any] = request.form if request.form else (request.get_json(silent=True) or {})
    source: dict[str, Any] = {k: v for k, v in request.args.items() if k not in body_source}
    source.update(body_source)

    try:
        kind = str(source.get("kind") or "ken_burns").strip().lower()
        if kind not in _ANIM_KINDS:
            return jsonify({"error": f"kind must be one of {', '.join(_ANIM_KINDS)}"}), 400
        fmt = str(source.get("format") or "webp").strip().lower()
        if fmt not in imageanim.ANIMATION_FORMATS:
            return jsonify({"error": f"format must be one of {', '.join(imageanim.ANIMATION_FORMATS)}"}), 400

        frames = _anim_int(source, "frames", 96)
        duration_ms = _anim_int(source, "duration_ms", imageanim.DEFAULT_DURATION_MS)
        sprite_cols = _anim_int(source, "sprite_cols", 0)
        sprite_rows = _anim_int(source, "sprite_rows", 0)

        if kind == "sprite" and (sprite_cols < 1 or sprite_rows < 1):
            return jsonify({"error": "the sprite kind needs sprite_cols and sprite_rows"}), 400

        # --- collect the source images -------------------------------------
        images: list[_PILImage.Image] = []
        for key in ("image", "images"):
            for file_obj in request.files.getlist(key):
                if file_obj and file_obj.filename:
                    images.append(_PILImage.open(BytesIO(file_obj.read())))
        images.extend(_anim_named_artifacts(source))

        if not images:
            return (
                jsonify(
                    {
                        "error": "no source image",
                        "hint": "send a file in `image`, a name in `artifact`, or base64 in `artifact_b64`",
                    }
                ),
                400,
            )
        if kind == "crossfade" and len(images) < 2:
            return jsonify({"error": f"crossfade needs 2 or more stills, got {len(images)}"}), 400
        if kind == "sprite" and len(images) > 1:
            return jsonify({"error": f"the sprite kind takes exactly 1 sheet, got {len(images)}"}), 400

        # The picture's own shape unless the caller names a size; a fixed square cut the sides off.
        asked_size = source.get("size") or source.get("width") or source.get("height")
        if not asked_size or str(asked_size).strip().lower() == "auto":
            one = images[0]
            if kind == "sprite":
                one = one.crop((0, 0, max(1, one.width // sprite_cols), max(1, one.height // sprite_rows)))
            width, height = imageanim.size_like(one)
        else:
            width, height = _anim_size(source)

        if width < 16 or height < 16:
            return jsonify({"error": "size must be at least 16x16"}), 400
        if width > _ANIM_MAX_DIM or height > _ANIM_MAX_DIM:
            return jsonify(
                {"error": f"size must not exceed {_ANIM_MAX_DIM}x{_ANIM_MAX_DIM} per axis (asked {width}x{height})"}
            ), 400
        if frames < 2:
            return jsonify({"error": "frames must be at least 2, or there is nothing to animate"}), 400
        if frames > _ANIM_MAX_FRAMES:
            return jsonify({"error": f"frames must not exceed {_ANIM_MAX_FRAMES} (asked {frames})"}), 400

        total_pixels = width * height * frames
        if total_pixels > _ANIM_MAX_TOTAL_PIXELS:
            return jsonify(
                {
                    "error": (
                        f"{frames} frames at {width}x{height} is {total_pixels / 1e6:.0f} megapixels, "
                        f"over the {_ANIM_MAX_TOTAL_PIXELS / 1e6:.0f} megapixel budget. "
                        "Fewer frames, or a smaller size."
                    )
                }
            ), 400
        spec = imageanim.AnimationSpec(
            kind=kind,
            size=(width, height),
            frames=frames,
            duration_ms=duration_ms,
            loop=_anim_int(source, "loop", 0),
            zoom_from=_anim_num(source, "zoom_from", 1.0),
            zoom_to=_anim_num(source, "zoom_to", 1.18),
            pan_x=_anim_num(source, "pan_x", 0.0),
            pan_y=_anim_num(source, "pan_y", 0.0),
            parallax=_anim_num(source, "parallax", 0.035),
            sprite_cols=sprite_cols,
            sprite_rows=sprite_rows,
            format=fmt,
            lossless=bool(source.get("lossless")),
            quality=_anim_int(source, "quality", 90),
        )

        started = _time.time()
        out = imageanim.build_animation(images, spec)
        blob = imageanim.encode_animation(out, spec)
        data_uri = f"data:image/{fmt};base64,{base64.b64encode(blob).decode('ascii')}"
        elapsed = _time.time() - started

        stamp = _time.strftime("%Y%m%d-%H%M%S")
        name = f"anim-{stamp}-{kind}-{width}x{height}.{fmt}"
        path = Path(benchmark.ARTIFACTS_DIR) / name
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(blob)
            download_url = f"/api/artifacts/{name}"
        except OSError as e:
            # A disk problem must not discard the render the user just asked for.
            return jsonify({"error": f"rendered, but could not save it: {e}", "data_uri": data_uri}), 500

        return jsonify(
            {
                "ok": True,
                "kind": kind,
                "format": fmt,
                "filename": name,
                "download_url": download_url,
                "size": [width, height],
                "frames": len(out),
                "duration_ms": spec.duration_ms,
                "total_ms": len(out) * spec.duration_ms,
                "bytes": len(blob),
                "seconds": round(elapsed, 2),
                "data_uri": data_uri,
            }
        )
    except _BadNumber as e:
        return jsonify({"error": f"{e.args[0]} must be a number (got {e.args[1]!r})"}), 400
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except _UnidentifiedImageError:
        return jsonify({"error": "that file is not an image Pillow can read"}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 500


def _anim_named_artifacts(source: Mapping[str, Any]) -> list[Any]:
    """Open every ``artifact`` / ``artifacts`` / ``artifact_b64`` source.

    Returns opened PIL images rather than paths or buffers, so the caller has
    one uniform type to deal with. imageanim.load_frames accepts Image | str |
    Path and nothing else -- handing it a BytesIO fails deep inside PIL rather
    than here, with a message about os.PathLike.
    """
    import binascii
    from base64 import b64decode
    from io import BytesIO

    from PIL import Image as _PILImage

    out: list[Any] = []
    names = [n for n in (source.get("artifact"), *(source.get("artifacts") or [])) if n]
    for name in names:
        out.append(_PILImage.open(_anim_artifact_path(str(name))))
    blobs = source.get("artifact_b64") or []
    for blob in blobs if isinstance(blobs, list) else [blobs]:
        raw = str(blob)
        if raw.startswith("data:"):
            _, _, raw = raw.partition(",")
        try:
            decoded = b64decode(raw, validate=False)
        except (binascii.Error, ValueError) as e:
            raise ValueError(f"artifact_b64 is not valid base64: {e}") from None
        if not decoded:
            raise ValueError("artifact_b64 decoded to zero bytes")
        out.append(_PILImage.open(BytesIO(decoded)))
    return out


def _anim_artifact_path(name: str) -> Path:
    """Resolve a name to a file inside data/artifacts, or refuse.

    os.path.basename alone is not enough: the caller passes this into PIL.open,
    and a symlink inside the directory would still read outside it.
    """
    base = Path(benchmark.ARTIFACTS_DIR).resolve()
    candidate = (base / os.path.basename(name)).resolve()
    if candidate.parent != base:
        raise ValueError(f"artifact {name!r} is outside the artifacts directory")
    if not candidate.is_file():
        raise ValueError(f"no artifact named {name!r}")
    return candidate


def _router_id_to_public(model_id: str) -> str:
    """Convert router model ID (with -- separator) to public name (with : separator)."""
    if "--" in model_id:
        family, tag = model_id.rsplit("--", 1)
        return f"{family}:{tag}"
    return model_id


def _get_router_text_models() -> list[str]:
    """Return all text/VL model IDs from llama-server router (includes standalone GGUFs without Ollama manifests)."""
    try:
        import configparser

        import httpx

        router_dir = Path(os.environ.get("ROUTER_MODELS_DIR", "/router-models"))
        ini_sections: set[str] | None = None
        if router_dir.is_dir():
            ini_path = router_dir / "models.ini"
            if ini_path.exists():
                try:
                    cfg = configparser.ConfigParser()
                    cfg.read(ini_path)
                    ini_sections = set(cfg.sections())
                except Exception:
                    ini_sections = None

        with httpx.Client(timeout=3.0) as client:
            resp = client.get(f"{LLAMA_SERVER_URL}/models")
            if resp.status_code == 200:
                # Filter out image-generation models (SD/flux/image-edit) and stale
                # entries whose GGUF symlink and models.ini section were already deleted.
                sd_keywords = ["image-edit", "qwen-image", "qwen_image", "sd", "flux", "diffusion"]
                models = resp.json().get("data", [])
                out = []
                for m in models:
                    mid = m["id"]
                    if any(kw in mid.lower() for kw in sd_keywords):
                        continue
                    if router_dir.is_dir():
                        gguf_exists = (router_dir / f"{mid}.gguf").exists() or (router_dir / f"{mid}.gguf").is_symlink()
                        in_ini = ini_sections is not None and mid in ini_sections
                        if not gguf_exists and not in_ini:
                            continue
                    out.append(_router_id_to_public(mid))
                return out
    except Exception:
        pass
    return []


def _get_active_text_model() -> str:
    """Helper to return the currently loaded model on proxy, or first available text/VL model."""
    try:
        import httpx

        with httpx.Client(timeout=3.0) as client:
            resp = client.get(f"{PROXY_URL}/admin/runtime", headers=get_proxy_headers())
            if resp.status_code == 200:
                active = resp.json().get("active_model")
                if active:
                    return active
            tags_resp = client.get(f"{PROXY_URL}/api/tags", headers=get_proxy_headers())
            if tags_resp.status_code == 200:
                models = tags_resp.json().get("models", [])
                text_models = [m["name"] for m in models if m.get("type") != "image"]
                if text_models:
                    return text_models[0]
    except Exception:
        pass
    # Final fallback: query llama-server router directly for any text/VL model
    router_models = _get_router_text_models()
    if router_models:
        return router_models[0]
    return ""


@app.route("/api/models/text")
def get_text_models():
    """Return all available text and vision-language models suitable for chat/vision tasks.
    Merges Ollama-registered models from proxy /api/tags with standalone router GGUFs
    (e.g. Qwen2.5-VL models that have no Ollama manifest).
    """
    import httpx

    try:
        ollama_models: list[str] = []
        with httpx.Client(timeout=5.0) as client:
            tags_resp = client.get(f"{PROXY_URL}/api/tags", headers=get_proxy_headers())
            if tags_resp.status_code == 200:
                for m in tags_resp.json().get("models", []):
                    if m.get("type") != "image":
                        ollama_models.append(m["name"])
    except Exception:
        ollama_models = []

    router_models = _get_router_text_models()

    # Merge, preserving order and deduplicating (':latest' form is canonicalized)
    seen: set[str] = set()
    combined: list[str] = []
    for name in ollama_models + router_models:
        canonical = _canonical_model_name(name)
        if canonical not in seen:
            seen.add(canonical)
            combined.append(canonical)

    return jsonify({"models": combined})


VISION_MODEL_WORDS = ("vl", "vision", "llava", "mmproj", "moondream", "cogvlm", "minicpm-v")


@app.route("/api/models/vision")
def get_vision_models():
    """Return only multimodal Vision-Language (VL) models capable of image analysis."""
    vl_keywords = VISION_MODEL_WORDS

    # Get all text/VL models
    all_models_resp = get_text_models()
    all_models = all_models_resp.get_json().get("models", [])

    # Filter strictly for Vision/VL models
    vision_models = [m for m in all_models if any(k in m.lower() for k in vl_keywords)]

    # The proxy knows which models have a picture encoder and which one is in memory; names do not tell.
    in_memory: set[str] = set()
    home = ""
    try:
        import httpx

        with httpx.Client(timeout=5.0) as client:
            listed = client.get(f"{PROXY_URL}/v1/vision/models", headers=get_proxy_headers())
        for entry in listed.json().get("data", []) if listed.status_code == 200 else []:
            name = _canonical_model_name(entry["id"])
            if name not in vision_models:
                vision_models.append(name)
            if entry.get("loaded"):
                in_memory.add(name)
            if entry.get("home"):
                home = name
    except Exception as e:
        print(f"Warning: vision model list unavailable: {e}")

    # The home model reads on both cards; right after a picture it is back in seconds, while the small
    # reader on the processor needs minutes. Then the one in memory, then by parameter count, largest first.
    def _sort_key(name: str) -> int:
        name_lower = name.lower()
        if "70b" in name_lower:
            return 70
        if "35b" in name_lower or "32b" in name_lower:
            return 35
        if "14b" in name_lower or "13b" in name_lower:
            return 14
        if "7b" in name_lower or "8b" in name_lower:
            return 7
        if "3b" in name_lower:
            return 3
        if "2b" in name_lower or "1.5b" in name_lower:
            return 2
        return 1

    vision_models.sort(key=lambda name: (name == home, name in in_memory, _sort_key(name)), reverse=True)
    return jsonify({"models": vision_models})


@app.route("/api/models/online")
def get_online_models_api():
    """Return configured online LLM providers and available catalog of online models."""
    try:
        from online_providers import online_model_provider

        return jsonify(
            {
                "providers": online_model_provider.get_configured_providers(),
                "models": online_model_provider.get_available_models(),
            }
        )
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/thermal/watchdog", methods=["GET"])
def get_thermal_watchdog_api():
    """Current thermal watchdog config + live temperatures."""
    try:
        from web.thermal import _read_live_temps, load_config

        cfg = load_config()
        try:
            temps = _read_live_temps()
        except Exception as e:
            temps = {"cpu": None, "gpu": None, "error": str(e)}
        return jsonify({"config": cfg, "temps": temps})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/thermal/watchdog", methods=["POST"])
def save_thermal_watchdog_api():
    """Save thermal watchdog settings (enabled flag + temperature thresholds)."""
    try:
        from web.thermal import save_config

        payload = request.get_json(force=True, silent=True) or {}
        cfg = save_config(payload)
        return jsonify({"success": True, "config": cfg})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


#: The model curator service (docker-compose.yml alpaca-curator). The dashboard
#: reaches it by name on the compose network and forwards CURATOR_TOKEN.
CURATOR_URL = os.environ.get("CURATOR_URL", "http://alpaca-curator:11436").rstrip("/")
CURATOR_TOKEN = os.environ.get("CURATOR_TOKEN", "").strip()
#: Curator paths the dashboard may call, by method. Anything else is a 404, so
#: the web app never becomes an open relay to the curator.
_CURATOR_GET = re.compile(
    r"^(health|routes|route-health|provider-status|provider-overview|track-record|pricing|models/detail|models/ratings|jobs"
    r"|jobs/[A-Za-z0-9_-]+|jobs/[A-Za-z0-9_-]+/events|jobs/[A-Za-z0-9_-]+/status"
    r"|costs|costs\.csv|lessons|work|work/finished"
    r"|harnesses|harness-sessions|harness-sessions/[A-Za-z0-9_-]+/[A-Za-z0-9_.-]+/messages"
    r"|jobs/[A-Za-z0-9_-]+/diff|jobs/[A-Za-z0-9_-]+/diff/file|jobs/[A-Za-z0-9_-]+/diff/lines"
    r"|jobs/[A-Za-z0-9_-]+/comments|jobs/[A-Za-z0-9_-]+/file"
    r"|reviews)$"
)
_CURATOR_MODEL_RE = re.compile(r"^[A-Za-z0-9/_.:\-@~+]{1,200}$")
_CURATOR_POST = re.compile(
    r"^(curate|catalog/refresh|probes/run|worktrees/cleanup|jobs/[A-Za-z0-9_-]+/cancel|jobs/[A-Za-z0-9_-]+/review"
    r"|jobs/[A-Za-z0-9_-]+/ai-review|jobs/[A-Za-z0-9_-]+/continue|jobs/reconcile-pushed|lessons|lessons/[A-Za-z0-9_-]+"
    r"|jobs/[A-Za-z0-9_-]+/comments|jobs/[A-Za-z0-9_-]+/verdict|jobs/[A-Za-z0-9_-]+/edits)$"
)
_CURATOR_PATCH = re.compile(
    r"^comments/[A-Za-z0-9_-]+$"
)
_CURATOR_DELETE = re.compile(
    r"^comments/[A-Za-z0-9_-]+$"
)
#: A single-route probe. The id is one safe path segment (route ids are
#: ``route_<hex>``), so a dot or a slash can never ride along as a traversal.
_CURATOR_ROUTE_PROBE = re.compile(r"^routes/([A-Za-z0-9_-]{1,128})/probe$")
#: Query args relayed to the curator events endpoint, and the values ``limit``
#: and ``hide_heartbeats`` must take to be forwarded at all. ``log_lines``
#: rides to the per-job status endpoint and must be digits only.
_CURATOR_EVENT_PARAMS = ("after", "limit", "hide_heartbeats", "log_lines")
#: Query args for the new review endpoints, all strictly validated.
_CURATOR_REVIEW_GET_PARAMS = {
    "reviews": ("state", "limit"),
    "jobs": ("base", "head", "context", "path", "side", "start", "end", "ref", "from_hunk"),
}
_CURATOR_BOOL_PARAMS = {"true", "false", "1", "0"}


@app.route("/api/curator/<path:sub>", methods=["GET", "POST", "PATCH", "DELETE"])
def curator_proxy_api(sub: str):
    """Relay the Curator tab's calls to the alpaca-curator service."""
    route_probe = None
    if request.method == "GET":
        if not _CURATOR_GET.match(sub):
            return jsonify({"error": "unknown curator endpoint"}), 404
    elif request.method == "POST":
        match = _CURATOR_ROUTE_PROBE.match(sub)
        if match:
            route_probe = match.group(1)
        elif not _CURATOR_POST.match(sub):
            return jsonify({"error": "unknown curator endpoint"}), 404
    elif request.method == "PATCH":
        if not _CURATOR_PATCH.match(sub):
            return jsonify({"error": "unknown curator endpoint"}), 404
    elif request.method == "DELETE" and not _CURATOR_DELETE.match(sub):
        return jsonify({"error": "unknown curator endpoint"}), 404
    if route_probe is not None:
        target = f"{CURATOR_URL}/api/routes/{route_probe}/probe"
    elif sub == "health":
        target = f"{CURATOR_URL}/health"
    else:
        target = f"{CURATOR_URL}/api/{sub}"
    headers = {"Authorization": f"Bearer {CURATOR_TOKEN}"} if CURATOR_TOKEN else {}
    # A catalog refresh walks every provider and a probe sweep runs real model
    # requests; give them room, keep plain reads snappy.
    if sub == "catalog/refresh":
        timeout = 120.0
    elif sub == "probes/run" or route_probe is not None:
        timeout = 60.0
    elif sub.endswith("/ai-review"):
        timeout = 90.0
    elif sub == "jobs/reconcile-pushed":
        timeout = 30.0
    else:
        timeout = 15.0
    try:
        if request.method == "GET":
            # Relay the paging args the Curator tab sends; a limit that is not
            # digits only, or a hide_heartbeats that is not a boolean, is
            # ignored rather than forwarded.
            params = {key: request.args[key] for key in _CURATOR_EVENT_PARAMS if key in request.args}
            if "limit" in params and not params["limit"].isdigit():
                del params["limit"]
            if "log_lines" in params and not params["log_lines"].isdigit():
                del params["log_lines"]
            if "hide_heartbeats" in params and params["hide_heartbeats"].lower() not in _CURATOR_BOOL_PARAMS:
                del params["hide_heartbeats"]
            # Forward the model query for models/detail (safe chars only, no traversal).
            if sub == "models/detail" and "model" in request.args:
                model = request.args.get("model", "")
                if _CURATOR_MODEL_RE.fullmatch(model) and ".." not in model and "//" not in model:
                    params["model"] = model
            # Forward costs/costs.csv query parameters.
            if sub in ("costs", "costs.csv"):
                for key in ("group", "from", "to", "model", "provider", "project"):
                    if key in request.args:
                        params[key] = request.args[key]
            # Forward the choices of the model ratings (7, 30, all; writer, fastest ...).
            if sub == "models/ratings":
                params |= {key: request.args[key] for key in ("period", "kind")
                           if re.fullmatch(r"[a-z0-9]{1,16}", request.args.get(key, ""))}
            # Forward the work tally's query parameters.
            if sub in ("work", "work/finished"):
                for key in ("by", "from", "to", "project", "tz", "limit"):
                    if key in request.args:
                        params[key] = request.args[key]
            # Forward the harness selector and working-directory filter for the
            # harness session reads. ``harness`` must be a known name and ``cwd``
            # a plain path (no traversal); the curator service re-validates both.
            if sub.startswith("harness-sessions") or sub == "harnesses":
                harness = request.args.get("harness", "")
                if harness and re.fullmatch(r"[a-z_]{1,64}", harness):
                    params["harness"] = harness
                cwd = request.args.get("cwd", "")
                if cwd and ".." not in cwd and "\x00" not in cwd:
                    params["cwd"] = cwd
            # Forward query args for review endpoints with strict validation.
            if sub == "reviews" and "state" in request.args:
                state = request.args.get("state", "")
                if state in ("waiting",):
                    params["state"] = state
            # For jobs/* diff and file endpoints
            if sub.startswith("jobs/") and ("/diff" in sub or sub.endswith("/file")):
                allowed = _CURATOR_REVIEW_GET_PARAMS.get("jobs", ())
                for key in allowed:
                    if key in request.args:
                        val = request.args.get(key, "")
                        if key in ("context", "start", "end", "limit", "from_hunk"):
                            if val.isdigit():
                                params[key] = val
                        elif key == "side":
                            if val in ("old", "new"):
                                params[key] = val
                        elif key == "path":
                            # Path must be safe: no traversal, no absolute, no '..' as path part
                            if val and not val.startswith("/") and "//" not in val:
                                # Split on '/' and check no part is exactly '..'
                                parts = val.split("/")
                                if ".." not in parts:
                                    params[key] = val
                        elif key in ("base", "head", "ref") and re.fullmatch(r"[A-Za-z0-9_-]{1,64}", val):
                            # SHA or ref name: alphanumeric and dash/underscore only
                            params[key] = val
            resp = httpx.get(target, headers=headers, params=params or None, timeout=timeout)
        elif request.method == "POST":
            # Validate JSON body is an object (not array, string, number, null)
            raw_body = request.get_json(silent=True)
            if raw_body is not None and not isinstance(raw_body, dict):
                return jsonify({"error": "Request body must be a JSON object"}), 400
            body = raw_body or {}
            # Inject author from session (signed-in name) for comments and verdict.
            # The server decides the author, not the browser. Drop any author the browser sent.
            if sub.endswith("/comments") or sub.endswith("/verdict") or sub.endswith("/edits"):
                # Use session username if available, else literal "dashboard"
                author = session.get("username") or "dashboard"
                body["author"] = author
            resp = httpx.post(target, headers=headers, json=body, timeout=timeout)
        elif request.method == "PATCH":
            # Validate JSON body is an object
            raw_body = request.get_json(silent=True)
            if raw_body is not None and not isinstance(raw_body, dict):
                return jsonify({"error": "Request body must be a JSON object"}), 400
            body = raw_body or {}
            if sub.startswith("comments/"):
                author = session.get("username") or "dashboard"
                body["author"] = author
            resp = httpx.patch(target, headers=headers, json=body, timeout=timeout)
        elif request.method == "DELETE":
            # DELETE doesn't need a body
            resp = httpx.delete(target, headers=headers, timeout=timeout)
    except httpx.TimeoutException:
        return jsonify({"error": "curator service timed out", "detail": "Timeout"}), 504
    except httpx.HTTPError as exc:
        return jsonify({"error": "curator service unreachable", "detail": type(exc).__name__}), 502
    try:
        body = resp.json()
    except ValueError:
        body = {"error": "curator returned a non-JSON response"}
    return jsonify(body), resp.status_code


@app.route("/api/online/providers", methods=["GET"])
def get_online_providers_credentials_api():
    """Return configured status and masked keys for all online providers."""
    try:
        from online_providers import online_model_provider

        return jsonify(
            {
                "providers": online_model_provider.get_masked_credentials(),
                "configured": online_model_provider.get_configured_providers(),
            }
        )
    except Exception as e:
        return jsonify({"error": str(e)}), 500


#: Which selected models depend on which .env key. Clearing a key leaves models
#: nobody can call, so they are dropped from the selection with it (history stays).
_ONLINE_KEY_PREFIXES = {
    "OPENROUTER_API_KEY": {"openrouter"},
    "HUGGING_FACE_TOKEN": {"huggingface", "hf"},
    "CLOUDFLARE_API_TOKEN": {"cloudflare"},
    "CLOUDFLARE_ACCOUNT_ID": {"cloudflare"},
    "OPENCODE_ZEN_API_KEY": {"opencode_zen", "opencode"},
    "OPENCODE_ZEN_BASE_URL": {"opencode_zen", "opencode"},
    "GROQ_API_KEY": {"groq"},
    "ORCAROUTER_API_KEY": {"orcarouter"},
    "GEMINI_API_KEY": {"gemini"},
}


def _drop_unconfigured_online_models(prefixes):
    """Forget the selected models of providers whose credentials just went away.

    The model grid and the benchmark pickers read this list, so a model left in it
    after its key was cleared is offered with nothing behind it. Its saved results go
    too: a provider with no credentials cannot run the model again, and a row that
    cannot be run is only a way to pick something that will fail.
    """
    if not prefixes:
        return []
    try:
        from online_providers import online_model_provider

        models = online_model_provider.get_selected_models() or []
        dropped = [m.get("id") for m in models if str(m.get("id", "")).split(":", 1)[0] in prefixes]
        if dropped:
            kept = [m for m in models if str(m.get("id", "")).split(":", 1)[0] not in prefixes]
            online_model_provider.save_selected_models(kept)
            for model_id in dropped:
                _purge_model_benchmarks(model_id)
        return dropped
    except Exception as e:
        print(f"[online] could not drop models of a removed provider: {e}")
        return []


@app.route("/api/online/providers/save", methods=["POST"])
def save_online_providers_credentials_api():
    """Save API credentials to .env and runtime."""
    try:
        from online_providers import online_model_provider

        data = request.get_json() or {}
        keys = {}
        if "alpaca_api_key" in data:
            keys["ALPACA_API_KEY"] = data["alpaca_api_key"].strip()
        if "openrouter_api_key" in data:
            keys["OPENROUTER_API_KEY"] = data["openrouter_api_key"].strip()
        if "huggingface_token" in data:
            keys["HUGGING_FACE_TOKEN"] = data["huggingface_token"].strip()
        if "cloudflare_api_token" in data:
            keys["CLOUDFLARE_API_TOKEN"] = data["cloudflare_api_token"].strip()
        if "cloudflare_account_id" in data:
            keys["CLOUDFLARE_ACCOUNT_ID"] = data["cloudflare_account_id"].strip()
        if "opencode_zen_api_key" in data:
            keys["OPENCODE_ZEN_API_KEY"] = data["opencode_zen_api_key"].strip()
        if "opencode_zen_base_url" in data:
            keys["OPENCODE_ZEN_BASE_URL"] = data["opencode_zen_base_url"].strip()
        if "groq_api_key" in data:
            keys["GROQ_API_KEY"] = data["groq_api_key"].strip()
        if "orcarouter_api_key" in data:
            keys["ORCAROUTER_API_KEY"] = data["orcarouter_api_key"].strip()
        if "gemini_api_key" in data:
            keys["GEMINI_API_KEY"] = data["gemini_api_key"].strip()

        result = online_model_provider.save_credentials(keys)
        cleared = set()
        for key, prefixes in _ONLINE_KEY_PREFIXES.items():
            if key in keys and not keys[key]:
                cleared |= prefixes
        if cleared:
            result["dropped_models"] = _drop_unconfigured_online_models(cleared)
        return jsonify(result)
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/online/providers/alpaca/generate", methods=["POST"])
def generate_alpaca_token_api():
    """Generate a cryptographically secure token for Alpaca proxy protection."""
    try:
        from online_providers import online_model_provider

        token = online_model_provider.generate_alpaca_token()
        return jsonify({"token": token, "success": True})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/online/providers/test", methods=["POST"])
def test_online_provider_connection_api():
    """Test connection to an online provider with provided or saved credentials."""
    try:
        from online_providers import online_model_provider

        data = request.get_json() or {}
        provider = data.get("provider", "")
        custom_keys = data.get("keys", {})

        result = asyncio.run(online_model_provider.test_connection(provider=provider, custom_keys=custom_keys))
        return jsonify(result)
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


LLM_SERVER_REASONING_FORMATS = ("auto", "none", "deepseek", "deepseek-legacy")


def _read_dotenv_values(keys):
    """Read raw values for keys from the repo .env file (the UI-owned source of truth)."""
    from online_providers import online_model_provider

    path = online_model_provider._find_dotenv_path()
    found = {}
    if path and path.exists():
        try:
            with open(path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        k, _, v = line.partition("=")
                        if k.strip() in keys:
                            found[k.strip()] = v.strip().strip("\"'")
        except Exception:
            pass
    return {k: found.get(k) for k in keys}


def _llama_server_live_env():
    """Environment of the running llama-server container, or None if unreachable."""
    try:
        client = docker.from_env()
        container = client.containers.get("llama-server")
        env = {}
        for item in container.attrs.get("Config", {}).get("Env") or []:
            if "=" in item:
                k, _, v = item.partition("=")
                env[k] = v
        return env
    except Exception:
        return None


@app.route("/api/settings/llm-server", methods=["GET"])
def get_llm_server_settings_api():
    """UI-owned llama-server reasoning settings: .env values vs live container values."""
    try:
        stored = _read_dotenv_values(["LLAMA_REASONING_BUDGET", "LLAMA_REASONING_FORMAT"])
        live = _llama_server_live_env() or {}
        live_budget = live.get("LLAMA_REASONING_BUDGET")
        live_format = live.get("LLAMA_REASONING_FORMAT")
        return jsonify(
            {
                "budget": stored.get("LLAMA_REASONING_BUDGET"),
                "format": stored.get("LLAMA_REASONING_FORMAT"),
                "live_budget": live_budget,
                "live_format": live_format,
                "needs_apply": (stored.get("LLAMA_REASONING_BUDGET") != live_budget)
                or (stored.get("LLAMA_REASONING_FORMAT") != live_format),
            }
        )
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


def _llama_recreate_kwargs(attrs, new_env):
    """Build docker-SDK create kwargs for llama-server from its live attrs.

    Pure function (no docker calls) so it is unit-testable. Everything is
    copied from the running container; only the two UI-owned reasoning values
    are replaced. No defaults live here.
    """
    config = attrs.get("Config", {}) or {}
    host_config = attrs.get("HostConfig", {}) or {}

    env = {}
    for item in config.get("Env") or []:
        if "=" in item:
            k, _, v = item.partition("=")
            env[k] = v
    env.update(new_env)

    volumes = {}
    for bind in host_config.get("Binds") or []:
        parts = bind.split(":")
        if len(parts) >= 2:
            volumes[parts[0]] = {"bind": parts[1], "mode": parts[2] if len(parts) > 2 else "rw"}

    ports = {}
    for cport, bindings in (host_config.get("PortBindings") or {}).items():
        host_ports = [b.get("HostPort") for b in (bindings or []) if b.get("HostPort")]
        if host_ports:
            ports[cport.split("/")[0]] = host_ports if len(host_ports) > 1 else host_ports[0]

    device_requests = []
    for d in host_config.get("DeviceRequests") or []:
        device_requests.append(
            docker.types.DeviceRequest(
                driver=d.get("Driver", ""),
                count=d.get("Count", 0),
                device_ids=d.get("DeviceIDs") or [],
                capabilities=d.get("Capabilities") or [],
                options=d.get("Options") or {},
            )
        )

    ulimits = []
    for u in host_config.get("Ulimits") or []:
        ulimits.append(docker.types.Ulimit(name=u.get("Name"), soft=u.get("Soft"), hard=u.get("Hard")))

    restart = (host_config.get("RestartPolicy") or {}).get("Name") or "always"
    log_cfg = host_config.get("LogConfig") or {}
    log_config = None
    if log_cfg.get("Type"):
        log_config = docker.types.LogConfig(type=log_cfg["Type"], config=log_cfg.get("Config") or {})

    kwargs = {
        "image": config.get("Image"),
        "command": config.get("Cmd"),
        "entrypoint": config.get("Entrypoint"),
        "environment": env,
        "volumes": volumes,
        "ports": ports,
        "mem_limit": host_config.get("Memory") or None,
        "cap_add": host_config.get("CapAdd"),
        "ulimits": ulimits or None,
        "device_requests": device_requests or None,
        "labels": (attrs.get("Config", {}).get("Labels") or None),
        "restart_policy": {"Name": restart},
        "log_config": log_config,
        "detach": True,
        "name": "llama-server",
    }
    networks = list((attrs.get("NetworkSettings", {}).get("Networks") or {}).keys())
    return kwargs, networks


def regenerate_models_ini_for_reasoning(budget: int, fmt: str) -> tuple[list[str], dict[str, str]]:
    """Rewrite every engine's models.ini so the new [*] reasoning defaults apply.

    The engines deliberately receive no --reasoning-budget / --reasoning-format
    on their command lines: llama.cpp lets the command line override a model's
    preset, which silently overrode every per-model reasoning-budget. The value
    an engine enforces is now the ``[*]`` default in its own models.ini, with a
    model's section overriding it, so saving the Settings-UI value has to
    regenerate all three ini files. Each engine reads its ini at model load.

    Returns ``(updated_engines, errors_by_engine)``; never raises, because a
    failed regeneration must not undo a saved .env value.
    """
    env = os.environ.copy()
    env["LLAMA_REASONING_BUDGET"] = str(budget)
    env["LLAMA_REASONING_FORMAT"] = fmt
    commands = [
        ("main", [sys.executable, puller_path, "reindex"]),
        ("prism", [sys.executable, puller_path, "reindex", "--engine", "prism"]),
        ("vision", [sys.executable, puller_path, "reindex", "--engine", "vision"]),
    ]
    updated = []
    errors = {}
    for engine, command in commands:
        try:
            result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=120)
        except Exception as exc:
            errors[engine] = str(exc)
            continue
        if result.returncode == 0:
            updated.append(engine)
        else:
            detail = (result.stderr or result.stdout or f"exit {result.returncode}").strip()
            errors[engine] = detail[-500:]
    return updated, errors


@app.route("/api/settings/llm-server", methods=["POST"])
def save_llm_server_settings_api():
    """Save UI-owned reasoning settings to .env, rewrite the models.ini defaults, recreate llama-server.

    A container recreate (not a restart) is required: compose .env values are
    baked in at container creation. The replacement is rebuilt from the live
    container's own attrs, so image/mounts/ports/GPU/networks are preserved.
    All three engines' models.ini files are regenerated too: the budget and
    format now reach llama.cpp through the ``[*]`` preset defaults, not through
    command line flags, and a model's own section overrides them.
    """
    try:
        from online_providers import online_model_provider

        data = request.get_json() or {}
        raw_budget = data.get("budget")
        fmt = str(data.get("format", "")).strip()
        try:
            budget = int(str(raw_budget).strip())
        except (TypeError, ValueError, AttributeError):
            return jsonify({"success": False, "error": "budget must be an integer (tokens, e.g. 2048)"}), 400
        if budget < 0:
            return jsonify({"success": False, "error": "budget must be >= 0"}), 400
        if fmt not in LLM_SERVER_REASONING_FORMATS:
            return (
                jsonify({"success": False, "error": f"format must be one of {list(LLM_SERVER_REASONING_FORMATS)}"}),
                400,
            )

        saved = online_model_provider.save_credentials(
            {"LLAMA_REASONING_BUDGET": str(budget), "LLAMA_REASONING_FORMAT": fmt}
        )
        if not saved.get("success"):
            return jsonify(saved), 500

        # The engines enforce the [*] default from models.ini, so the saved
        # values only take effect once every engine's ini is regenerated.
        models_ini_updated, models_ini_errors = regenerate_models_ini_for_reasoning(budget, fmt)

        try:
            client = docker.from_env()
            old = client.containers.get("llama-server")
            kwargs, networks = _llama_recreate_kwargs(
                old.attrs,
                {"LLAMA_REASONING_BUDGET": str(budget), "LLAMA_REASONING_FORMAT": fmt},
            )
            with contextlib.suppress(Exception):
                old.stop(timeout=30)
            with contextlib.suppress(Exception):
                old.remove(force=True)
            new_container = client.containers.run(**kwargs)
            for net in networks:
                with contextlib.suppress(Exception):
                    client.networks.get(net).connect(new_container)
            with contextlib.suppress(Exception):
                new_container.start()
        except Exception as e:
            return (
                jsonify(
                    {
                        "success": False,
                        "saved": True,
                        "models_ini_updated": models_ini_updated,
                        "models_ini_errors": models_ini_errors,
                        "error": f".env saved but llama-server recreate failed: {e}. "
                        "Recreate llama-server (docker compose up -d llama-server) to apply.",
                    }
                ),
                500,
            )
        return jsonify(
            {
                "success": True,
                "saved": True,
                "applied": True,
                "budget": budget,
                "format": fmt,
                "models_ini_updated": models_ini_updated,
                "models_ini_errors": models_ini_errors,
            }
        )
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/online/models/search", methods=["GET"])
def search_online_models_api():
    """Search and discover live online models from remote APIs."""
    try:
        from online_providers import online_model_provider

        provider = request.args.get("provider", "all")
        query = request.args.get("query", "")
        free_only = request.args.get("free_only", "false").lower() in ("true", "1", "yes")

        models = asyncio.run(
            online_model_provider.fetch_live_models(provider=provider, query=query, free_only=free_only)
        )
        return jsonify({"success": True, "models": models, "count": len(models)})
    except Exception as e:
        return jsonify({"success": False, "models": [], "count": 0, "error": str(e)}), 500


@app.route("/api/online/models/selected", methods=["GET", "POST"])
def selected_online_models_api():
    """Get or save user's custom selection of online models."""
    try:
        from online_providers import online_model_provider

        if request.method == "POST":
            data = request.get_json() or {}
            models = data.get("models", [])
            for m in models:
                if isinstance(m, dict) and m.get("id"):
                    model_tracker.record_model_seen(m["id"], source=m.get("provider", "online"))
                    # Re-adding to the selection clears any removal-hiding.
                    with contextlib.suppress(Exception):
                        model_tracker.set_hidden(m["id"], False)
            result = online_model_provider.save_selected_models(models)
            return jsonify(result)

        models = online_model_provider.get_selected_models()
        return jsonify({"success": True, "models": models, "count": len(models)})
    except Exception as e:
        return jsonify({"success": False, "models": [], "error": str(e)}), 500


@app.route("/api/online/models/remove", methods=["POST"])
def remove_online_model_api():
    """Remove an online model from the selection and/or purge its benchmark data.

    Body: {model (required, e.g. "openrouter:deepseek/deepseek-v4.1-flash"),
           remove_model (default True), remove_benchmarks (default False)}
    - remove_model: drop the entry from data/online_models_selected.json
      (benchmark history is kept, so the model still shows as previously
      benchmarked via scan_historical_benchmarks).
    - remove_benchmarks: purge general + SharedLLM results via
      _purge_model_benchmarks (selection entry is kept).
    At least one of the two flags must be true.
    """
    try:
        from online_providers import online_model_provider

        data = request.get_json() or {}
        model = (data.get("model") or "").strip()
        if not model:
            return jsonify({"success": False, "error": "model is required"}), 400
        if not online_model_provider.is_online_model(model):
            return (
                jsonify(
                    {
                        "success": False,
                        "error": f'"{model}" is not an online model; use /api/models/delete for local models',
                    }
                ),
                400,
            )
        remove_model = data.get("remove_model", True)
        remove_benchmarks = data.get("remove_benchmarks", False)
        if not remove_model and not remove_benchmarks:
            return jsonify(
                {"success": False, "error": "nothing to do: enable remove_model and/or remove_benchmarks"}
            ), 400

        model_removed = False
        selection_count = None
        if remove_model:
            selected = online_model_provider.get_selected_models() or []

            def _matches(entry: dict) -> bool:
                return any((entry.get(k) or "") == model for k in ("id", "name", "label"))

            remaining = [m for m in selected if not (isinstance(m, dict) and _matches(m))]
            model_removed = len(remaining) != len(selected)
            save_res = online_model_provider.save_selected_models(remaining)
            if not save_res.get("success"):
                return (
                    jsonify({"success": False, "error": f"failed to update selection: {save_res.get('error')}"}),
                    500,
                )
            selection_count = len(remaining)
            if not remove_benchmarks:
                # History is kept but the entry must stay out of the run list:
                # without this, pastOnlineModels resurrects the row from
                # tracking and the removal looks like a no-op (even if the model
                # was only a previously-benchmarked row and not in selection).
                with contextlib.suppress(Exception):
                    model_tracker.set_hidden(model, True)

        purge_info: dict = {}
        if remove_benchmarks:
            purge_info = _purge_model_benchmarks(model)

        return jsonify(
            {
                "success": True,
                "model": model,
                "model_removed": model_removed,
                "selection_count": selection_count,
                "benchmark_results_removed": purge_info,
            }
        )
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/models/tracking")
def get_models_tracking_api():
    """Returns tracking summary for newly added models vs previously benchmarked items."""
    try:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            direct_models = loop.run_until_complete(benchmark.discover_all_models())
            proxy_models = loop.run_until_complete(benchmark.discover_all_proxy_models())
        finally:
            loop.close()

        router_models = _get_router_text_models()
        combined_local = list(dict.fromkeys(direct_models + proxy_models + router_models))

        from online_providers import online_model_provider

        online_models = online_model_provider.get_selected_models()

        summary = model_tracker.get_tracking_summary(
            current_local_models=combined_local, current_online_models=online_models
        )
        return jsonify(summary)
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/vision/describe", methods=["POST"])
def vision_describe_api():
    """Analyze an uploaded image using Vision AI and output a detailed image description."""
    import base64
    from io import BytesIO

    import httpx
    from PIL import Image

    try:
        if "file" not in request.files and "image" not in request.files:
            return jsonify({"error": "No image file uploaded"}), 400

        file_obj = request.files.get("file") or request.files.get("image")
        img_bytes = file_obj.read()

        img = Image.open(BytesIO(img_bytes)).convert("RGB")
        img.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=90)
        b64_image = base64.b64encode(buf.getvalue()).decode("utf-8")

        prompt = (
            "Analyze this image in detail for an AI image editing assistant. "
            "Provide a concise, vivid description covering: "
            "1. Subject & Pose\n"
            "2. Hair, Makeup, or Key Features\n"
            "3. Outfit & Accessories\n"
            "4. Background Environment & Scene\n"
            "5. Lighting & Color Palette.\n\n"
            "Return a clean 2-3 sentence summary describing the scene accurately."
        )

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_image}"}},
                ],
            }
        ]

        model = (request.form.get("model") or request.args.get("model", "")).strip()
        if not model:
            v_resp = get_vision_models()
            v_data = v_resp.get_json() if hasattr(v_resp, "get_json") else {}
            v_models = v_data.get("models", []) if isinstance(v_data, dict) else []
            if v_models:
                model = v_models[0]
            else:
                t_resp = get_text_models()
                t_data = t_resp.get_json() if hasattr(t_resp, "get_json") else {}
                t_models = t_data.get("models", []) if isinstance(t_data, dict) else []
                model = t_models[0] if t_models else "qwen2.5-vl:latest"

        proxy_model = model.replace("--", ":") if ("--" in model and ":" not in model) else model
        model_used = model
        description = ""
        error_detail = None

        with httpx.Client(timeout=_VISION_WAIT) as client:
            # Pre-warm / ensure model is loaded in proxy first
            with contextlib.suppress(Exception):
                client.post(
                    f"{PROXY_URL}/admin/models/switch",
                    json={"model": proxy_model},
                    headers=get_proxy_headers(),
                    timeout=_VISION_WAIT,
                )

            try:
                resp = client.post(
                    f"{PROXY_URL}/v1/chat/completions",
                    json={
                        "model": proxy_model,
                        "messages": messages,
                        "max_tokens": 400,
                        "temperature": 0.2,
                        "chat_template_kwargs": {"enable_thinking": False},
                    },
                    headers=get_proxy_headers(),
                )
                if resp.status_code == 200:
                    description = resp.json()["choices"][0]["message"]["content"].strip()
                else:
                    error_detail = f"Proxy returned HTTP {resp.status_code}: {resp.text[:200]}"
                    app.logger.warning(
                        "Vision describe: model %s returned %s - %s", model, resp.status_code, resp.text[:200]
                    )
            except Exception as exc:
                error_detail = f"Connection error: {exc}"
                app.logger.warning("Vision describe: request failed - %s", exc)

            if not description or "error" in description.lower():
                err_msg = error_detail or "Vision AI model returned an empty response"
                app.logger.error("Vision describe failed for model %s: %s", model, err_msg)
                return jsonify({"error": f"Vision AI analysis failed ({model}): {err_msg}"}), 500

            return jsonify(
                {
                    "status": "success",
                    "image_description": description,
                    "model_used": model_used,
                }
            )
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/vision/synthesize_edit_prompt", methods=["POST"])
def vision_synthesize_edit_prompt_api():
    """Synthesize a master Stable Diffusion / Qwen-Image edit prompt based on base description + requested changes."""
    import httpx

    data = request.get_json() or {}
    base_desc = data.get("base_description", "").strip()
    desired_changes = data.get("desired_changes", "").strip()
    style_preset = data.get("style_preset", "photorealistic").strip()

    if not base_desc or not desired_changes:
        return jsonify({"error": "base_description and desired_changes are required"}), 400

    model = (data.get("model") or "").strip()
    if not model:
        t_resp = get_text_models()
        t_data = t_resp.get_json() if hasattr(t_resp, "get_json") else {}
        t_models = t_data.get("models", []) if isinstance(t_data, dict) else []
        if not t_models:
            return (
                jsonify(
                    {
                        "error": "No text models available to synthesize an edit prompt. "
                        "Pull a text model or pass 'model' in the request."
                    }
                ),
                503,
            )
        model = _model_for_writing() or t_models[0]

    proxy_model = model.replace("--", ":") if ("--" in model and ":" not in model) else model

    target_image_model = (data.get("target_image_model") or "").lower()
    preserve_face = data.get("preserve_face", True)
    if "redesign" in style_preset.lower() or "change face" in style_preset.lower():
        preserve_face = False

    negative = (
        "painting, illustration, cartoon, digital art, anime, drawing, sketch, watercolor, "
        "oil painting, rendered, CGI, 3D render, plastic skin, airbrushed, doll, "
        "blurry, low resolution, distorted geometry, noise, grain, overexposed"
    )
    if preserve_face:
        negative += ", deformed face, changed identity, different person, altered face"

    face_inst = (
        "Keep the subject's face, facial features, identity, and skin texture exactly the same."
        if preserve_face
        else "Allow changing the subject's face and identity to match the new character style."
    )

    if "qwen" in target_image_model:
        system_msg = (
            "You are an expert at writing image editing instructions for Qwen Image Edit (an instruction-following VLM). "
            "The AI editor understands plain English instructions - it does NOT use Stable Diffusion tag syntax. "
            "Your task is to write a single, clear, natural language editing instruction. "
            "Critical rules: "
            "1. Write in natural language, like instructions to a human photo editor. "
            "2. Start with what to CHANGE, then state what to KEEP the same. "
            f"3. {face_inst} "
            "4. Specify that the output should be a photorealistic photograph, not a painting or digital art. "
            "5. Output ONLY the final instruction - no explanations, no preamble, no quotes."
        )
    elif "flux" in target_image_model:
        system_msg = (
            "You are an expert prompt engineer for Flux image generation models. "
            "Your task is to write a rich, detailed natural-language description of the modified image. "
            "Critical rules: "
            "1. Describe the full scene in vivid visual detail. "
            f"2. {face_inst} "
            "3. Output ONLY the final prompt paragraph - no explanations, no quotes, no preamble."
        )
    else:  # Stable Diffusion / SDXL
        face_tag = "preserve exact face and identity, " if preserve_face else ""
        system_msg = (
            "You are an expert AI image prompt engineer for Stable Diffusion and SDXL in-painting. "
            "Your task is to write a single, cohesive Stable Diffusion img2img prompt. "
            "Critical rules: "
            "1. Combine original scene elements with requested modifications cleanly using descriptive tags and keywords. "
            f"2. {face_tag}Include quality tags: photorealistic photograph, 8k resolution, RAW photo, sharp focus, professional photography. "
            "3. Output ONLY the final synthesized prompt string - no explanations, no quotes, no preamble."
        )

    user_msg = (
        f"Original scene: {base_desc}\n"
        f"Requested changes: {desired_changes}\n"
        f"Style goal: {style_preset}\n"
        f"Target Model: {target_image_model}\n\n"
        f"Write the prompt now:"
    )

    try:
        with httpx.Client(timeout=120.0) as client:
            resp = client.post(
                f"{PROXY_URL}/v1/chat/completions",
                json={
                    "model": proxy_model,
                    "messages": [
                        {"role": "system", "content": system_msg},
                        {"role": "user", "content": user_msg},
                    ],
                    "max_tokens": 600,
                    "temperature": 0.4,
                    "think": False,
                },
                headers=get_proxy_headers(),
            )
            if resp.status_code == 200:
                raw = resp.json()["choices"][0]["message"]["content"].strip()
                # Strip any thinking blocks thinking models may emit
                import re

                master_prompt = re.sub(r"<think>.*?</think>\s*", "", raw, flags=re.DOTALL).strip()
            else:
                app.logger.warning(
                    "Synthesis: model %s returned %s - %s", proxy_model, resp.status_code, resp.text[:300]
                )
                master_prompt = ""

            if not master_prompt:
                master_prompt = (
                    f"photorealistic photograph, {base_desc}, {desired_changes}, preserve exact face and identity, "
                    f"{style_preset} style, 8k resolution, RAW photo, DSLR camera, natural lighting, "
                    f"sharp focus, real skin texture, professional photography"
                )

            return jsonify(
                {
                    "status": "success",
                    "master_prompt": master_prompt,
                    "suggested_negative": negative,
                }
            )
    except Exception as exc:
        app.logger.warning("Synthesis: request failed - %s", exc)
        master_prompt = (
            f"photorealistic photograph, {base_desc}, {desired_changes}, preserve exact face and identity, "
            f"{style_preset} style, 8k resolution, RAW photo, DSLR camera, natural lighting, sharp focus"
        )
        return jsonify(
            {
                "status": "success",
                "master_prompt": master_prompt,
                "suggested_negative": negative,
            }
        )


def expand_benchmark_groups(
    groups: list[str] | None, test_ids: list[str] | None
) -> tuple[list[str] | None, list[str] | None]:
    """Resolve the Quick Benchmark pseudo-group into real groups + test ids.

    ``quick_benchmark`` is a selection of existing tests, not a category of its
    own, so results keep filing under each test's real category (and keep their
    history, hashes and outdated tracking). Any other groups selected alongside
    it run in full; an explicit ``test_ids`` list (including the outdated-only
    list) narrows the result rather than widening it.
    """
    if not groups or QUICK_BENCHMARK_GROUP not in groups:
        return groups, test_ids
    id_to_cat = {t["id"]: cat for cat, tests in benchmark.tests_config.items() for t in tests}
    others = {g for g in groups if g != QUICK_BENCHMARK_GROUP}
    ids = {tid for tid in QUICK_BENCHMARK_IDS if tid in id_to_cat}
    ids |= {tid for tid, cat in id_to_cat.items() if cat in others}
    if test_ids:
        ids &= set(test_ids)
    return sorted({id_to_cat[t] for t in ids}), sorted(ids)


@app.route("/api/run", methods=["POST"])
def start_benchmark():
    """Start standard benchmarking process"""
    global cancel_event, benchmark_thread, active_run
    with active_run_lock:
        if active_run["status"] == "running" or _external_run_active():
            return jsonify({"error": "Benchmark is already running"}), 409

    data = request.get_json() or {}
    models = data.get("models", [])
    use_proxy = data.get("use_proxy", True)
    test_ids = data.get("test_ids", None)
    resume = bool(data.get("resume", False))
    groups = data.get("groups", None)
    tiers = data.get("tiers", None)
    outdated_only = bool(data.get("outdated_only", False))

    # Empty lists mean "no filter on this axis" (e.g. user clicked None on Target
    # Tests and selected specific Benchmark Groups). Never let [] wipe out groups
    # during intersection and silently trigger the full suite.
    if isinstance(test_ids, list) and len(test_ids) == 0:
        test_ids = None
    if isinstance(groups, list) and len(groups) == 0:
        groups = None

    if not models:
        return jsonify({"error": "No models specified"}), 400

    requested_groups = groups
    had_explicit_filter = bool(groups or test_ids)
    if outdated_only:
        test_ids = _outdated_test_ids(models)
    groups, test_ids = expand_benchmark_groups(groups, test_ids)
    if outdated_only and not test_ids:
        return jsonify(
            {
                "status": "No outdated benchmarks",
                "message": "All benchmark definitions are up to date for the selected models - nothing to redo.",
            }
        ), 200
    if had_explicit_filter and not groups and not test_ids:
        return jsonify(
            {
                "error": "No benchmarks matched the combination of selected groups and target tests.",
            }
        ), 400

    if _use_external_runner():
        with _benchmark_enqueue_lock:
            if _external_run_active() or active_run["status"] == "running":
                return jsonify({"error": "Benchmark is already running"}), 409
            job = benchmark_runs.enqueue(
                "general",
                {
                    "models": models,
                    "use_proxy": use_proxy,
                    "test_ids": test_ids,
                    "resume": resume,
                    "groups": groups,
                    "tiers": tiers,
                },
            )
            with active_run_lock:
                active_run.update(
                    {
                        "status": "running",
                        "type": "general",
                        "run_id": job["run_id"],
                        "models": models,
                        "use_proxy": use_proxy,
                        "tests_completed": 0,
                        "total_tests": 0,
                        "current_model": None,
                        "current_test": None,
                        "current_category": None,
                        "results": [],
                        "test_results": [],
                        "start_time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                        "saved_as": None,
                        "error": None,
                        "groups": requested_groups,
                        "tiers": tiers,
                    }
                )
                snapshot = dict(active_run)
            return jsonify(
                {
                    "status": "Benchmark queued",
                    "run_id": job["run_id"],
                    "active_run": snapshot,
                }
            )

    with active_run_lock:
        cancel_event = threading.Event()
        callback = get_progress_callback("general")

        active_run["status"] = "running"
        active_run["type"] = "general"
        active_run["models"] = models
        active_run["use_proxy"] = use_proxy
        active_run["tests_completed"] = 0
        active_run["total_tests"] = 0
        active_run["results"] = []
        active_run["start_time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        active_run["saved_as"] = None
        active_run["groups"] = requested_groups
        active_run["tiers"] = tiers

        benchmark_thread = threading.Thread(
            target=run_general_in_thread,
            args=(models, use_proxy, cancel_event, callback, test_ids, resume, groups, tiers),
            daemon=True,
        )
        benchmark_thread.start()

    return jsonify({"status": "Benchmark started", "active_run": dict(active_run)})


@app.route("/api/sandbox/serve", methods=["POST"])
def sandbox_serve():
    """Host benchmark-produced web/Node/Python code on a local port for viewing."""
    data = request.get_json() or {}
    code = data.get("code", "")
    lang = data.get("lang", "html")
    if not code:
        return jsonify({"error": "No code provided"}), 400
    res = serve_app(code, lang)
    if res.get("error"):
        return jsonify({"error": res["error"]}), 500
    return jsonify(res)


def _serve_container_host_port(container_id: str, container_port: str = "6080") -> str | None:
    """Resolve a serving container's published host port via the docker socket.

    ``container_port`` selects which in-container port to resolve (``6080`` =
    websockify/noVNC video, ``8090`` = game-audio MP3 stream). Serve
    containers publish both now, so the lookup pins the requested port and
    only falls back to the first available binding for pre-audio containers.
    """
    wanted = f"{container_port}/tcp"
    try:
        client = docker.DockerClient(base_url="unix:///var/run/docker.sock")
        try:
            c = client.containers.get(container_id)
            ports = c.ports or {}
            if ports.get(wanted):
                hp = ports[wanted][0].get("HostPort")
                if hp:
                    return str(hp)
            for bindings in ports.values():
                if bindings:
                    hp = bindings[0].get("HostPort")
                    if hp:
                        return str(hp)
        finally:
            client.close()
    except Exception as e:  # pragma: no cover - runtime dependent
        app.logger.warning("serve proxy: cannot resolve port for %s: %s", container_id[:12], e)
        return None
    return None


# Execution-trace markers injected into vnc.html (see sandbox_serve_proxy).
# Head script arms window.__vncTrace + a fetch call-tracer; tail script
# proves the parser reached end of body. Inert for normal use.
# _VNC_VD_GUARD races VideoDecoder.isConfigSupported with an 8s timeout:
# noVNC's browser.js top-level await suspends the whole viewer module on a
# never-settling media-stack call (seen on a phone with a cold media stack:
# perpetual spinner, zero errors). A wedged check degrades to
# {supported:false} so the viewer falls back to classic VNC encodings.
_VNC_TRACE_HEAD = (
    b'<script>window.__vncTrace=["head"];'
    b"try{var _vf=window.fetch.bind(window);window.fetch=function(u,o){"
    b'try{window.__vncTrace.push("fetch>"+String(u).slice(-48))}catch(_){}'
    b"return _vf(u,o).then(function(r){"
    b'try{window.__vncTrace.push("ok:"+r.status+">"+String(u).slice(-48))}catch(_){}return r},'
    b"function(e){try{window.__vncTrace.push('fail>'+String(u).slice(-48))}catch(_){}throw e});};"
    b"}catch(_){}</script>"
)
_VNC_VD_GUARD = (
    b"<script>try{var _VD=window.VideoDecoder;"
    b"if(_VD&&_VD.isConfigSupported){"
    b"var _VDis=_VD.isConfigSupported.bind(_VD);"
    b"var _VDG=function(cfg){return new _VD(cfg);};"
    b"Object.setPrototypeOf(_VDG,_VD);_VDG.prototype=_VD.prototype;"
    b"_VDG.isConfigSupported=function(c){return Promise.race([_VDis(c),"
    b"new Promise(function(res){setTimeout(function(){res({supported:false})},8000);})]);};"
    b"window.VideoDecoder=_VDG;}}catch(_){}</script>"
)
_VNC_TRACE_TAIL = b"<script>try{window.__vncTrace.push('body-end')}catch(_){}</script>"
# noVNC's core/util/browser.js top-level-awaits _checkWebCodecsH264DecodeSupport
# at module evaluation. On a phone with a cold media stack that check never
# settles (nor throws): the whole viewer module suspends silently and the page
# sits at its spinner with zero errors. The VideoDecoder guard above only caps
# isConfigSupported; the wedge can sit downstream (configure/decode/flush), so
# the entire check is raced with a 10s `false` fallback instead. Healthy
# clients keep H.264; wedged ones fall back to classic VNC encodings.
# Rewritten only when the vendored line matches exactly once.
_VNC_TLA_ANCHOR = b"await _checkWebCodecsH264DecodeSupport()"
_VNC_TLA_RACED = (
    b"await (async function(){try{return await Promise.race(["
    b"_checkWebCodecsH264DecodeSupport(),new Promise(function(__ar){"
    b"setTimeout(function(){__ar(false)},10000);})]);}catch(__e){return false;}})()"
)


@app.route("/serve/<container_id>/", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"])
@app.route("/serve/<container_id>/<path:subpath>", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"])
def sandbox_serve_proxy(container_id: str, subpath: str = ""):
    """Reverse-proxy a sandboxed app through the dashboard origin.

    The dashboard is reached over port 5000 (LAN, VPN, or a forwarded/external
    host), while sandbox apps bind random ephemeral ports that external networks
    cannot reach. This route tunnels the app through the dashboard's own origin so
    it works from anywhere. The web container reaches the sandbox's published port
    via ``host.docker.internal`` (compose ``extra_hosts`` host-gateway).
    """
    host_port = _serve_container_host_port(container_id)
    if not host_port:
        return jsonify({"error": "Serving container not found or no published port"}), 404

    upstream = f"http://host.docker.internal:{host_port}"
    url = f"{upstream}/{subpath}"
    query = request.query_string.decode("utf-8") if request.query_string else ""
    if query:
        url = f"{url}?{query}"

    fwd_headers = {
        k: v
        for k, v in request.headers.items()
        if k.lower() not in ("host", "content-length", "connection", "transfer-encoding", "accept-encoding")
    }
    fwd_headers["Host"] = f"host.docker.internal:{host_port}"

    body = request.get_data() if request.method in ("POST", "PUT", "PATCH") else None
    try:
        with httpx.Client(timeout=60.0, follow_redirects=False) as client:
            resp = client.request(
                request.method,
                url,
                headers=fwd_headers,
                content=body,
            )
    except httpx.HTTPError as e:
        return jsonify({"error": f"Upstream unreachable: {e}"}), 502

    resp_headers = {}
    for k, v in resp.headers.items():
        if k.lower() in ("content-length", "connection", "transfer-encoding", "content-encoding"):
            continue
        resp_headers[k] = v
    body_out = resp.content
    # Phone-debug trace: the noVNC viewer page can sit at its "connecting"
    # spinner with zero errors while its inline module silently suspends
    # (e.g. on a never-settling fetch). Inject two inert marker scripts into
    # vnc.html only: the head one arms a fetch call-tracer, the body-end one
    # proves the parser reached the end. The launcher reads
    # frame.__vncTrace, giving a direct execution trace of the module.
    # _VNC_VD_GUARD is functional (not a marker): it timeout-guards the
    # VideoDecoder capability check that noVNC top-level-awaits, so a wedged
    # phone media stack degrades to classic encodings instead of hanging.
    # Modified responses are marked no-store: the URLs are per-session, so
    # caching buys nothing, and it guarantees a wedged client never replays
    # a stale pre-fix copy of these files from its HTTP cache.
    if request.method == "GET" and resp.status_code == 200 and isinstance(
        body_out, (bytes, bytearray)
    ):
        ctype = resp.headers.get("content-type", "")
        if subpath.endswith("vnc.html") and "html" in ctype:
            marked = bytes(body_out)
            if b"</head>" in marked and b"</body>" in marked:
                marked = marked.replace(b"</head>", _VNC_TRACE_HEAD + _VNC_VD_GUARD + b"</head>", 1)
                marked = marked.replace(b"</body>", _VNC_TRACE_TAIL + b"</body>", 1)
                body_out = marked
                resp_headers["Cache-Control"] = "no-store"
        elif (
            subpath.endswith("core/util/browser.js")
            and "javascript" in ctype
            and bytes(body_out).count(_VNC_TLA_ANCHOR) == 1
        ):
            body_out = bytes(body_out).replace(_VNC_TLA_ANCHOR, _VNC_TLA_RACED, 1)
            resp_headers["Cache-Control"] = "no-store"
    return Response(
        body_out,
        status=resp.status_code,
        headers=resp_headers,
        content_type=resp.headers.get("content-type", "text/html"),
    )


@app.route("/serve/audio/<container_id>")
def sandbox_serve_audio(container_id: str):
    """Stream a serving container's game audio (MP3) through the dashboard origin.

    The sandbox runs a virtual PulseAudio null sink (noVNC/RFB carries video
    only, so game sound rides this side channel). The MP3 encoder is lazy: it
    is started on demand here (one encoder per listener, joining the monitor
    at the live edge), serves this connection, then exits when the browser
    disconnects - so no stale backlog can accrue between listeners and idle
    containers burn no encoder CPU. This route tunnels that stream through
    the dashboard's own origin so the launcher page's ``<audio>`` element
    works from any network, exactly like ``/serve/`` does for video.
    Infinite stream: short connect timeout retried ~3s (covers encoder boot),
    then no read timeout (MP3 frames flow continuously, even for silence, so
    reads never idle).
    """
    # Fire-and-forget: at most one encoder can bind port 8090, so a redundant
    # start exits harmlessly. Never fails the request (retry + 502 below).
    with contextlib.suppress(Exception):
        ensure_audio_encoder(container_id)
    host_port = _serve_container_host_port(container_id, "8090")
    if not host_port:
        return jsonify({"error": "Serving container not found or has no audio stream"}), 404
    upstream = f"http://host.docker.internal:{host_port}/audio.mp3"
    # The encoder needs a moment to boot and bind (fresh process per
    # listener), so a connect raced into that window is routine. Retry
    # briefly before giving up with a 502.
    resp = None
    client = None
    last_error: Exception | None = None
    for _ in range(6):
        try:
            client = httpx.Client(timeout=httpx.Timeout(connect=2.0, read=None, write=10.0, pool=10.0))
            req = client.build_request("GET", upstream, headers={"Accept": "audio/mpeg"})
            resp = client.send(req, stream=True)
            last_error = None
            break
        except httpx.HTTPError as e:
            last_error = e
            if client is not None:
                with contextlib.suppress(Exception):
                    client.close()
            client = None
            time.sleep(0.5)
    if resp is None:
        return jsonify({"error": f"Audio upstream unreachable: {last_error}"}), 502
    if resp.status_code != 200:
        with contextlib.suppress(Exception):
            resp.close()
        if client is not None:
            with contextlib.suppress(Exception):
                client.close()
        return jsonify({"error": f"Audio upstream returned HTTP {resp.status_code}"}), 502

    def generate():
        try:
            for chunk in resp.iter_bytes():
                if chunk:
                    yield chunk
        finally:
            with contextlib.suppress(Exception):
                resp.close()
            if client is not None:
                with contextlib.suppress(Exception):
                    client.close()

    return Response(
        generate(),
        status=200,
        headers={"Cache-Control": "no-store", "Accept-Ranges": "none", "X-Accel-Buffering": "no"},
        content_type="audio/mpeg",
    )


def _ws_proxy_pump(src, dst, counter):
    """Relay WebSocket frames from ``src`` to ``dst`` until either side closes."""
    try:
        while True:
            data = src.receive()
            if data is None:
                break
            counter[0] += 1
            counter[1] += len(data) if isinstance(data, (bytes, str)) else 0
            dst.send(data)
    except Exception as e:  # pragma: no cover - transport dependent
        counter[2] = f"{type(e).__name__}: {e}"
    finally:
        with contextlib.suppress(Exception):
            dst.close()


@app.route("/serve/ws/<container_id>/", methods=["GET"], websocket=True)
@app.route("/serve/ws/<container_id>/<path:ws_path>", methods=["GET"], websocket=True)
def sandbox_serve_ws_proxy(container_id: str, ws_path: str = ""):
    """Tunnel a sandbox app's WebSocket endpoint through the dashboard origin.

    noVNC connects to ``ws://<host>:<host_port>/websockify`` which is
    not reachable from a remote machine - only port 5000 is forwarded. This route
    terminates the browser's WebSocket on the dashboard and relays frames to the
    sandbox container's websockify via ``host.docker.internal``.
    """
    host_port = _serve_container_host_port(container_id)
    if not host_port:
        app.logger.warning("WS bridge: unknown session %s", container_id[:12])
        return jsonify({"error": "Serving container not found or no published port"}), 404

    from simple_websocket import Client, Server

    peer = request.environ.get("REMOTE_ADDR", "?")
    try:
        # Negotiate the 'binary' subprotocol like a real websockify server:
        # noVNC offers ['binary', 'base64'] and degrades without a selection.
        ws = Server(request.environ, subprotocols=["binary", "base64"])
    except Exception as e:  # pragma: no cover - transport dependent
        app.logger.warning("WS bridge: handshake failed for %s: %s", container_id[:12], e)
        return jsonify({"error": f"WebSocket handshake failed: {e}"}), 400

    app.logger.info("WS bridge: browser %s connected for session %s", peer, container_id[:12])
    upstream = None
    try:
        upstream = Client.connect(f"ws://host.docker.internal:{host_port}/websockify")
    except Exception as e:
        app.logger.warning("WS bridge: upstream unreachable for %s: %s", container_id[:12], e)
        with contextlib.suppress(Exception):
            ws.close()
        return jsonify({"error": f"Upstream websocket unreachable: {e}"}), 502

    import time as _time

    started = _time.monotonic()
    up_frames = [0, 0, ""]
    down_frames = [0, 0, ""]
    t1 = threading.Thread(target=_ws_proxy_pump, args=(ws, upstream, up_frames), daemon=True)
    t2 = threading.Thread(target=_ws_proxy_pump, args=(upstream, ws, down_frames), daemon=True)
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    app.logger.info(
        "WS bridge: session %s closed after %.0fs (up %d frames/%dB %s, down %d frames/%dB %s)",
        container_id[:12],
        _time.monotonic() - started,
        up_frames[0],
        up_frames[1],
        up_frames[2],
        down_frames[0],
        down_frames[1],
        down_frames[2],
    )
    return ""


@app.route("/api/sandbox/serve_ui", methods=["POST"])
def sandbox_serve_ui():
    """Run benchmark-produced X11/UI code (e.g. pygame) and stream it to a browser iframe."""
    data = request.get_json() or {}
    code = data.get("code", "")
    lang = data.get("lang", "python")
    if not code:
        return jsonify({"error": "No code provided"}), 400
    try:
        timeout = int(data.get("timeout", 600))
    except (TypeError, ValueError):
        timeout = 600
    # Container PID1 (sleep timeout+60) reaps the session when it expires:
    # an arcade play session outliving the default 600 s would otherwise
    # die mid-game with no message. Clamp to [60 s, 8 h].
    timeout = max(60, min(28800, timeout))
    res = serve_ui(
        code,
        lang,
        name=data.get("name", "alpaca-ui"),
        exclusive=bool(data.get("exclusive", False)),
        timeout=timeout,
    )
    if res.get("error"):
        return jsonify({"error": res["error"]}), 500
    return jsonify(res)


@app.route("/api/sandbox/stop_serve", methods=["POST"])
def sandbox_stop_serve():
    """Stop a serving container started by /api/sandbox/serve."""
    data = request.get_json() or {}
    cid = data.get("container_id")
    if not cid:
        return jsonify({"error": "No container_id provided"}), 400
    return jsonify(stop_serve(cid))


@app.route("/api/sandbox/ui_inner_status", methods=["POST"])
def sandbox_ui_inner_status():
    """Log a noVNC inner-frame state reported by the launcher page.

    The phone's noVNC client runs where we can't see it; the launcher
    already polls the inner #noVNC_status DOM and beacons it here so a
    silent mobile stream failure shows up in the web logs with the
    exact noVNC state text (connecting/connected/disconnect reason).
    """
    data = request.get_json(silent=True) or {}
    # Long probes (module-trace) need the full detail; keep the cap high
    # so the log line carries the whole story, not a prefix.
    app.logger.info(
        "UI inner status: session %s state=%s detail=%s",
        str(data.get("container_id") or "?")[:12],
        data.get("state"),
        str(data.get("detail") or "")[:2000],
    )
    return jsonify({"ok": True})


@app.route("/api/sandbox/ui/exec", methods=["POST"])
def sandbox_ui_exec():
    """Run an arbitrary shell command inside a UI container (launcher terminal)."""
    data = request.get_json() or {}
    cid = data.get("container_id")
    command = (data.get("command") or "").strip()
    if not cid:
        return jsonify({"error": "No container_id provided"}), 400
    if not command:
        return jsonify({"error": "No command provided"}), 400
    return jsonify(ui_exec(cid, command))


@app.route("/api/sandbox/ui/status", methods=["POST"])
def sandbox_ui_status():
    """Report a UI container's runtime state (pid, exit code, stdout tail)."""
    data = request.get_json() or {}
    cid = data.get("container_id")
    if not cid:
        return jsonify({"error": "No container_id provided"}), 400
    return jsonify(ui_status(cid))


@app.route("/api/sandbox/ui/screenshot", methods=["POST"])
def sandbox_ui_screenshot():
    """Capture the current Xvfb framebuffer of a UI container as a PNG (base64)."""
    data = request.get_json() or {}
    cid = data.get("container_id")
    if not cid:
        return jsonify({"error": "No container_id provided"}), 400
    return jsonify(ui_screenshot(cid))


@app.route("/api/sandbox/ui/restart", methods=["POST"])
def sandbox_ui_restart():
    """Relaunch the app inside a UI container on the same X display."""
    data = request.get_json() or {}
    cid = data.get("container_id")
    if not cid:
        return jsonify({"error": "No container_id provided"}), 400
    return jsonify(ui_restart(cid))


def _settings_scan_summary(results_dir: Path) -> list[dict]:
    """settings_scan.py results for the Model Profiles tab.

    Every data/llm_benchmarks/settings_scan*.json is read oldest first, so a
    newer scan's winner replaces an older one; each model's probes come from
    the file its current winner (or failure) came from. Probe responses (the
    generated code, kilobytes each) are left out.
    """
    probe_fields = ("label", "tps", "prompt_tps", "ttft_ms", "tokens", "vram_peak_mb", "valid", "validity_error", "error")
    models: dict[str, dict] = {}
    files = sorted(results_dir.glob("settings_scan*.json"), key=lambda f: f.stat().st_mtime)
    for f in files:
        try:
            data = json.loads(f.read_text())
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        by_model: dict[str, dict] = {}
        for key, rec in data.items():
            if not isinstance(rec, dict) or "::" not in key:
                continue
            model, _, rest = key.partition("::")
            kind = rest.split("::", 1)[0]
            entry = by_model.setdefault(model, {"winner": None, "failed": None, "probes": []})
            if kind == "winner":
                entry["winner"] = {k: rec.get(k) for k in ("label", "settings", "tps", "vram_peak_mb", "verified_at")}
            elif kind == "failed":
                entry["failed"] = rec.get("error")
            elif kind in ("long", "hill"):
                entry["probes"].append({"phase": kind, **{k: rec.get(k) for k in probe_fields}})
        for model, entry in by_model.items():
            if entry["winner"] or entry["failed"] or model not in models:
                entry["probes"].sort(key=lambda p: -(p.get("tps") or 0))
                models[model] = {"model": model, "file": f.name, **entry}
    return sorted(models.values(), key=lambda m: -((m.get("winner") or {}).get("tps") or 0))


@app.route("/api/settings-scans", methods=["GET"])
def settings_scans():
    """Per-model settings-scan winners and the probes behind them, for the
    models that are still registered (old scan files name removed models)."""
    try:
        models = _settings_scan_summary(benchmark.RESULTS_DIR)
        import configparser

        cp = configparser.ConfigParser(delimiters=("=",))
        cp.read(str(get_models_ini_path()))
        registered = set(cp.sections())
        if registered:
            models = [m for m in models if m["model"] in registered]
        return jsonify({"models": models})
    except Exception as e:
        return jsonify({"models": [], "error": str(e)}), 500


@app.route("/api/benchmark/groups", methods=["GET"])
def benchmark_groups():
    """List the available benchmark groups (top-level categories)."""
    try:
        # Quick Benchmark first: it is the one to reach for, and a selection
        # across the others rather than a category (see expand_benchmark_groups).
        groups = [QUICK_BENCHMARK_GROUP, *sorted(benchmark.tests_config.keys())]
        return jsonify({"groups": groups, "quick_benchmark": list(QUICK_BENCHMARK_IDS)})
    except Exception as e:
        return jsonify({"groups": [], "error": str(e)})


@app.route("/api/run/shared_llm", methods=["POST"])
def start_shared_llm_benchmark():
    """Start SharedLLM task validation benchmarking process"""
    global cancel_event, benchmark_thread, active_run
    with active_run_lock:
        if active_run["status"] == "running" or _external_run_active():
            return jsonify({"error": "Benchmark is already running"}), 409

    data = request.get_json() or {}
    models = data.get("models", [])
    use_proxy = data.get("use_proxy", True)
    test_ids = data.get("test_ids") or None  # None means run all
    custom_keys = data.get("custom_keys") or None
    repeats = data.get("repeats") or 1

    if not models:
        return jsonify({"error": "No models specified"}), 400

    if _use_external_runner():
        with _benchmark_enqueue_lock:
            if _external_run_active() or active_run["status"] == "running":
                return jsonify({"error": "Benchmark is already running"}), 409
            job = benchmark_runs.enqueue(
                "shared_llm",
                {
                    "models": models,
                    "use_proxy": use_proxy,
                    "test_ids": test_ids,
                    "custom_keys": custom_keys,
                    "repeats": repeats,
                },
            )
            with active_run_lock:
                active_run.update(
                    {
                        "status": "running",
                        "type": "shared_llm",
                        "run_id": job["run_id"],
                        "models": models,
                        "use_proxy": use_proxy,
                        "tests_completed": 0,
                        "total_tests": 0,
                        "current_model": None,
                        "current_test": None,
                        "current_category": None,
                        "results": [],
                        "test_results": [],
                        "start_time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                        "saved_as": None,
                        "error": None,
                    }
                )
                snapshot = dict(active_run)
            return jsonify(
                {
                    "status": "SharedLLM Benchmark queued",
                    "run_id": job["run_id"],
                    "active_run": snapshot,
                }
            )

    with active_run_lock:
        cancel_event = threading.Event()
        callback = get_progress_callback("shared_llm")

        active_run["status"] = "running"
        active_run["type"] = "shared_llm"
        active_run["models"] = models
        active_run["use_proxy"] = use_proxy
        active_run["tests_completed"] = 0
        active_run["total_tests"] = 0
        active_run["results"] = []
        active_run["start_time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        active_run["saved_as"] = None

        benchmark_thread = threading.Thread(
            target=run_shared_llm_in_thread,
            args=(models, use_proxy, cancel_event, callback, test_ids, custom_keys, repeats),
            daemon=True,
        )
        benchmark_thread.start()

    return jsonify({"status": "SharedLLM Benchmark started", "active_run": dict(active_run)})


@app.route("/api/tests/multistep", methods=["GET"])
def list_multistep_workflows():
    """List registered multi-step agentic workflows."""
    try:
        workflows = [
            {
                "id": w["id"],
                "category": w["category"],
                "label": w["label"],
                "description": w.get("description", ""),
                "steps": len(w["steps"]),
                "type": "multistep",
            }
            for w in multistep_benchmark.get_all_workflows()
        ]
        return jsonify({"tests": workflows})
    except Exception as e:
        return jsonify({"tests": [], "error": str(e)})


BUNDLED_THREE_JS = Path(__file__).resolve().parent.parent / "three.min.js"


def _serve_artifact_three_js():
    if not BUNDLED_THREE_JS.is_file():
        return jsonify({"error": "Artifact dependency not found"}), 404
    return send_file(
        str(BUNDLED_THREE_JS),
        mimetype="application/javascript",
        as_attachment=request.args.get("download", "0") == "1",
        download_name="three.min.js",
    )


@app.route("/api/multistep/artifact/<path:filename>", methods=["GET"])
def serve_multistep_artifact(filename):
    """Serve a multi-step workflow artifact (final game HTML or per-turn raw text).

    Only files that live inside ARTIFACTS_DIR are served; path traversal and
    non-artifact extensions are rejected so this cannot read arbitrary files.
    """
    try:
        base = Path(multistep_benchmark.ARTIFACTS_DIR).resolve()
        target = (base / filename).resolve()
        if base != target and base not in target.parents:
            return jsonify({"error": "Invalid artifact path"}), 400
        if filename.rsplit("/", 1)[-1] == "three.min.js":
            return _serve_artifact_three_js()
        if not target.is_file():
            return jsonify({"error": "Artifact not found"}), 404
        if target.suffix.lower() not in (".html", ".txt"):
            return jsonify({"error": "Unsupported artifact type"}), 400
        mimetype = "text/html" if target.suffix.lower() == ".html" else "text/plain"
        return send_file(str(target), mimetype=mimetype)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


def _annotate_multistep_artifact_urls(data: dict) -> dict:
    """Attach web-viewable URLs to multistep result payloads.

    Adds task.artifact_url (final assembled document) and
    step.response_url (per-turn raw response) when those files exist,
    so the dashboard can link to the FULL generated code instead of the
    truncated response excerpt stored in the snapshot.
    """
    try:
        base = Path(multistep_benchmark.ARTIFACTS_DIR).resolve()
        for rec in data.get("results", []):
            for task in rec.get("tasks", []):
                art = task.get("artifact")
                if art:
                    p = Path(art)
                    if (base / p.name).is_file():
                        task["artifact_url"] = f"/api/multistep/artifact/{p.name}"
                for step in task.get("steps") or []:
                    rp = step.get("response_path")
                    if rp and (base / Path(rp).name).is_file():
                        step["response_url"] = f"/api/multistep/artifact/{Path(rp).name}"
    except Exception:
        pass
    return data


@app.route("/api/run/multistep", methods=["POST"])
def start_multistep_benchmark():
    """Start a multi-step agentic benchmark run (long multi-turn workflows)"""
    global cancel_event, benchmark_thread, active_run
    with active_run_lock:
        if active_run["status"] == "running" or _external_run_active():
            return jsonify({"error": "Benchmark is already running"}), 409

    data = request.get_json() or {}
    models = data.get("models", [])
    use_proxy = data.get("use_proxy", True)
    workflow_ids = data.get("workflow_ids") or None  # None means run all
    custom_keys = data.get("custom_keys")

    if not models:
        return jsonify({"error": "No models specified"}), 400

    if _use_external_runner():
        with _benchmark_enqueue_lock:
            if _external_run_active() or active_run["status"] == "running":
                return jsonify({"error": "Benchmark is already running"}), 409
            job = benchmark_runs.enqueue(
                "multistep",
                {
                    "models": models,
                    "use_proxy": use_proxy,
                    "workflow_ids": workflow_ids,
                    "custom_keys": custom_keys,
                },
            )
            with active_run_lock:
                active_run.update(
                    {
                        "status": "running",
                        "type": "multistep",
                        "run_id": job["run_id"],
                        "models": models,
                        "use_proxy": use_proxy,
                        "tests_completed": 0,
                        "total_tests": 0,
                        "current_model": None,
                        "current_test": None,
                        "current_category": None,
                        "results": [],
                        "test_results": [],
                        "start_time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                        "saved_as": None,
                        "error": None,
                    }
                )
                snapshot = dict(active_run)
            return jsonify(
                {
                    "status": "MultiStep Benchmark queued",
                    "run_id": job["run_id"],
                    "active_run": snapshot,
                }
            )

    with active_run_lock:
        cancel_event = threading.Event()
        callback = get_progress_callback("multistep")

        active_run["status"] = "running"
        active_run["type"] = "multistep"
        active_run["models"] = models
        active_run["use_proxy"] = use_proxy
        active_run["tests_completed"] = 0
        active_run["total_tests"] = 0
        active_run["results"] = []
        active_run["start_time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        active_run["saved_as"] = None

        benchmark_thread = threading.Thread(
            target=run_multistep_in_thread,
            args=(models, use_proxy, cancel_event, callback, workflow_ids, custom_keys),
            daemon=True,
        )
        benchmark_thread.start()

    return jsonify({"status": "MultiStep Benchmark started", "active_run": dict(active_run)})


@app.route("/api/benchmark/kill", methods=["POST"])
def kill_benchmark():
    """Force-kill the benchmark worker and finalize the job.

    The normal Cancel Run button is cooperative: the benchmark checks a cancel
    event between tests/models.  This endpoint is the escape hatch for a stuck
    or runaway run: it kills the worker container (Docker restarts it) and marks
    the job as killed.  The marker file also lets the worker exit itself if the
    Docker kill is unavailable.
    """
    if not _use_external_runner():
        # Thread mode has no worker container; kill the in-process run.
        return _kill_inprocess_benchmark()
    with _benchmark_enqueue_lock:
        ext = benchmark_runs.read_active() or {}
        run_id = str(ext.get("run_id") or "")
        status = str(ext.get("status") or "")
        if not run_id:
            pending = benchmark_runs.pending_jobs()
            if pending:
                try:
                    job = json.loads(pending[0].read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    job = {}
                run_id = str(job.get("run_id") or pending[0].stem)
                status = "queued"
        if not run_id or status not in ("running", "queued"):
            return jsonify({"error": "No active benchmark is running"}), 400
        benchmark_runs.request_kill(run_id)
        container_killed = False
        if status == "running":
            container_killed = _kill_benchmark_runner_container()
        benchmark_runs.finalize_killed(run_id, "Killed by user")
        if status == "running" and not container_killed:
            # finish() clears the markers; re-arm the fallback when Docker could
            # not kill the worker so the worker still exits itself.
            benchmark_runs.request_kill(run_id)
        with active_run_lock:
            active_run.update(
                {
                    "status": "killed",
                    "error": "Killed by user",
                    "current_model": None,
                    "current_test": None,
                    "current_category": None,
                }
            )
        socketio.emit("benchmark_cancelled", {"message": "Benchmark killed by user"})
        return jsonify(
            {
                "status": "killed",
                "run_id": run_id,
                "container_killed": container_killed,
            }
        )


@app.route("/api/cancel", methods=["POST"])
def cancel_benchmark():
    """Cancel currently running benchmark"""
    global cancel_event, active_run
    if _use_external_runner():
        with _benchmark_enqueue_lock:
            ext = benchmark_runs.read_active() or {}
            run_id = str(ext.get("run_id") or "")
            cancelled = False
            if run_id and ext.get("status") in ("running", "queued"):
                benchmark_runs.request_cancel(run_id)
                cancelled = True
            if benchmark_runs.cancel_pending():
                cancelled = True
            if cancelled:
                with active_run_lock:
                    active_run["status"] = "cancelled"
                    active_run["current_model"] = None
                    active_run["current_test"] = None
                    active_run["current_category"] = None
                socketio.emit("benchmark_cancelled", {"message": "Cancellation requested by user"})
                return jsonify({"status": "Cancellation requested"})

    with active_run_lock:
        if active_run["status"] != "running" or cancel_event is None:
            return jsonify({"error": "No active benchmark is running"}), 400

        cancel_event.set()
        active_run["status"] = "cancelled"
        active_run["current_model"] = None
        active_run["current_test"] = None
        active_run["current_category"] = None

        socketio.emit("benchmark_cancelled", {"message": "Cancellation requested by user"})
    return jsonify({"status": "Cancellation requested"})


@app.route("/api/results")
def get_results_list():
    """List all saved benchmark result files (both general and SharedLLM types)"""
    try:
        # Load General results
        general_dir = benchmark.RESULTS_DIR
        general_files = list(general_dir.glob("benchmarks_*.json")) if general_dir.exists() else []

        # Load SharedLLM results
        shared_dir = shared_llm_benchmark.RESULTS_DIR
        shared_files = list(shared_dir.glob("shared_llm_benchmarks_*.json")) if shared_dir.exists() else []

        # Load MultiStep results
        multistep_dir = multistep_benchmark.RESULTS_DIR
        multistep_files = list(multistep_dir.glob("multistep_benchmarks_*.json")) if multistep_dir.exists() else []

        # Load per-model result files (results follow the model)
        per_model_general = list(benchmark.MODELS_DIR.glob("general_*.json")) if benchmark.MODELS_DIR.exists() else []
        per_model_shared = (
            list(shared_llm_benchmark.MODELS_DIR.glob("shared_*.json"))
            if shared_llm_benchmark.MODELS_DIR.exists()
            else []
        )
        per_model_multistep = (
            list(multistep_benchmark.MODELS_DIR.glob("multistep_*.json"))
            if multistep_benchmark.MODELS_DIR.exists()
            else []
        )

        results_list = []

        def _append_result(file_path, type_name):
            try:
                with open(file_path) as f:
                    data = json.load(f)
                results_list.append(
                    {
                        "filename": file_path.name,
                        "type": type_name,
                        "generated_at": data.get("generated_at"),
                        "benchmark_type": data.get("benchmark_type"),
                        "models_tested": data.get("models_tested"),
                        "status": data.get("status", "completed"),
                        "models": [r.get("model") for r in data.get("results", []) if r.get("model")],
                        "per_model": bool(data.get("per_model")),
                        "saved_as": str(file_path),
                    }
                )
            except Exception as fe:
                print(f"Error reading file {file_path.name}: {fe}")

        # Process general files
        for file_path in general_files:
            _append_result(file_path, "general")

        # Process SharedLLM files
        for file_path in shared_files:
            _append_result(file_path, "shared_llm")

        # Process MultiStep files
        for file_path in multistep_files:
            _append_result(file_path, "multistep")

        # Process per-model files last so per-model (latest per model) is authoritative on dedupe
        for file_path in per_model_general:
            _append_result(file_path, "general")
        for file_path in per_model_shared:
            _append_result(file_path, "shared_llm")
        for file_path in per_model_multistep:
            _append_result(file_path, "multistep")

        # Sort files by timestamp (newest first)
        results_list.sort(key=lambda x: x.get("generated_at") or "", reverse=True)
        return jsonify({"results": results_list})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


def _rebuild_per_model_files():
    """Prune per-model aggregate files that no longer have any backing run snapshot.

    Run snapshots are the source of truth for benchmark history; per-model files
    are derived aggregates. After a run snapshot is deleted, drop per-model files
    for models that no longer appear in ANY remaining run snapshot so a deleted
    run no longer lingers in the UI. Existing per-model files for models still
    covered by a snapshot are left untouched (they are authoritative and may hold
    newer data than any single snapshot).
    """
    try:
        general_snapshots = (
            sorted(benchmark.RESULTS_DIR.glob("benchmarks_*.json")) if benchmark.RESULTS_DIR.exists() else []
        )
        shared_snapshots = (
            sorted(shared_llm_benchmark.RESULTS_DIR.glob("shared_llm_benchmarks_*.json"))
            if shared_llm_benchmark.RESULTS_DIR.exists()
            else []
        )
        multistep_snapshots = (
            sorted(multistep_benchmark.RESULTS_DIR.glob("multistep_benchmarks_*.json"))
            if multistep_benchmark.RESULTS_DIR.exists()
            else []
        )

        # Models still covered by at least one remaining run snapshot.
        general_models: set[str] = set()
        shared_models: set[str] = set()
        multistep_models: set[str] = set()
        for snapshot_path in general_snapshots:
            try:
                with open(snapshot_path) as f:
                    snapshot = json.load(f)
            except Exception:
                continue
            general_models.update(r.get("model") for r in snapshot.get("results", []) if r.get("model"))
        for snapshot_path in shared_snapshots:
            try:
                with open(snapshot_path) as f:
                    snapshot = json.load(f)
            except Exception:
                continue
            shared_models.update(r.get("model") for r in snapshot.get("results", []) if r.get("model"))
        for snapshot_path in multistep_snapshots:
            try:
                with open(snapshot_path) as f:
                    snapshot = json.load(f)
            except Exception:
                continue
            multistep_models.update(r.get("model") for r in snapshot.get("results", []) if r.get("model"))

        # Remove per-model files for models no longer covered by any run snapshot.
        if benchmark.MODELS_DIR.exists():
            for pm_path in benchmark.MODELS_DIR.glob("general_*.json"):
                try:
                    with open(pm_path) as f:
                        pm = json.load(f)
                except Exception:
                    continue
                model = pm.get("model")
                if model and model not in general_models:
                    os.remove(pm_path)
        if shared_llm_benchmark.MODELS_DIR.exists():
            for pm_path in shared_llm_benchmark.MODELS_DIR.glob("shared_*.json"):
                try:
                    with open(pm_path) as f:
                        pm = json.load(f)
                except Exception:
                    continue
                model = pm.get("model")
                if model and model not in shared_models:
                    os.remove(pm_path)
        if multistep_benchmark.MODELS_DIR.exists():
            for pm_path in multistep_benchmark.MODELS_DIR.glob("multistep_*.json"):
                try:
                    with open(pm_path) as f:
                        pm = json.load(f)
                except Exception:
                    continue
                model = pm.get("model")
                if model and model not in multistep_models:
                    os.remove(pm_path)
    except Exception as e:
        print(f"[results] _rebuild_per_model_files error: {e}")


@app.route("/api/results/<filename>", methods=["GET", "DELETE"])
def get_result_detail(filename):
    """Get or delete a specific benchmark result file"""
    try:
        filename = os.path.basename(filename)

        # Determine directory based on name prefix.
        # NOTE: "shared_llm_" MUST be checked before "shared_" because run files
        # are named "shared_llm_benchmarks_*.json" and would otherwise be
        # misrouted to the per-model MODELS_DIR (which only holds "shared_<model>.json").
        # Same pattern for MultiStep: run snapshots are "multistep_benchmarks_*",
        # per-model files are "multistep_<model>.json".
        if filename.startswith("multistep_benchmarks_"):
            file_path = multistep_benchmark.RESULTS_DIR / filename
        elif filename.startswith("multistep_"):
            file_path = multistep_benchmark.MODELS_DIR / filename
        elif filename.startswith("shared_llm_"):
            file_path = shared_llm_benchmark.RESULTS_DIR / filename
        elif filename.startswith("shared_"):
            file_path = shared_llm_benchmark.MODELS_DIR / filename
        elif filename.startswith("general_"):
            file_path = benchmark.MODELS_DIR / filename
        else:
            file_path = benchmark.RESULTS_DIR / filename

        if not file_path.exists():
            return jsonify({"error": "Result file not found"}), 404

        if request.method == "DELETE":
            was_run_snapshot = bool(
                filename.startswith("benchmarks_")
                or filename.startswith("shared_llm_benchmarks_")
                or filename.startswith("multistep_benchmarks_")
            )
            was_per_model = bool(
                filename.startswith("general_") or filename.startswith("shared_") or filename.startswith("multistep_")
            )
            affected_models = set()
            try:
                with open(file_path) as f:
                    doc = json.load(f)
                if doc.get("model"):
                    affected_models.add(doc.get("model"))
                for r in doc.get("results", []):
                    if r.get("model"):
                        affected_models.add(r.get("model"))
            except Exception:
                pass

            os.remove(file_path)

            # Run snapshots are the source of truth for per-model aggregates.
            # If we just removed a run snapshot, rebuild the per-model files from the
            # remaining snapshots so deleted runs no longer linger in the views.
            if was_run_snapshot:
                _rebuild_per_model_files()

            # If a per-model file was removed directly, prune from latest snapshots
            if was_per_model:
                for am in affected_models:
                    latest_gen = benchmark.RESULTS_DIR / "all_benchmarks_latest.json"
                    if latest_gen.exists():
                        try:
                            with open(latest_gen) as f:
                                ldoc = json.load(f)
                            ldoc["results"] = [m for m in ldoc.get("results", []) if m.get("model") != am]
                            with open(latest_gen, "w") as f:
                                json.dump(ldoc, f, indent=2, default=str)
                        except Exception:
                            pass
                    latest_sh = shared_llm_benchmark.RESULTS_DIR / "all_shared_benchmarks_latest.json"
                    if latest_sh.exists():
                        try:
                            with open(latest_sh) as f:
                                ldoc = json.load(f)
                            ldoc["results"] = [m for m in ldoc.get("results", []) if m.get("model") != am]
                            with open(latest_sh, "w") as f:
                                json.dump(ldoc, f, indent=2, default=str)
                        except Exception:
                            pass
                    latest_ms = multistep_benchmark.RESULTS_DIR / "all_multistep_benchmarks_latest.json"
                    if latest_ms.exists():
                        try:
                            with open(latest_ms) as f:
                                ldoc = json.load(f)
                            ldoc["results"] = [m for m in ldoc.get("results", []) if m.get("model") != am]
                            with open(latest_ms, "w") as f:
                                json.dump(ldoc, f, indent=2, default=str)
                        except Exception:
                            pass

            with contextlib.suppress(Exception):
                model_tracker.scan_historical_benchmarks()

            return jsonify({"status": "deleted", "filename": filename})

        with open(file_path) as f:
            data = json.load(f)
        if filename.startswith("multistep"):
            data = _annotate_multistep_artifact_urls(data)
        return jsonify(data)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/benchmarks/export", methods=["GET"])
def export_benchmarks():
    """Export all general benchmark data for every model.

    Query params:
      format=json (default) -> full JSON document
      format=csv           -> flat per-test CSV
      model=<name>         -> restrict to a single model
    """
    try:
        fmt = (request.args.get("format") or "json").lower()
        model_filter = request.args.get("model")

        if fmt == "learning":
            harness_filter = (request.args.get("harness") or "").strip()
            source_filter = (request.args.get("source") or "").strip()
            eligible_only = (request.args.get("eligible_only") or "").lower() in {"1", "true", "yes"}
            records = []
            reasons: dict[str, int] = {}

            def _add_record(record: dict, mname: str | None, category: str | None, fallback_provenance=None):
                if model_filter and mname != model_filter:
                    return
                enriched = dict(record)
                enriched.setdefault("model", mname)
                enriched.setdefault("test_category", category)
                if fallback_provenance and not enriched.get("provenance"):
                    enriched["provenance"] = fallback_provenance
                learning = build_learning_record(enriched)
                prov = learning.get("provenance") or {}
                if source_filter and prov.get("source") != source_filter:
                    return
                if harness_filter and prov.get("harness") != harness_filter:
                    return
                if eligible_only and not learning["training_eligible"]:
                    return
                reason = learning.get("exclusion_reason") or "eligible"
                reasons[reason] = reasons.get(reason, 0) + 1
                records.append(learning)

            general_sources = [benchmark.RESULTS_DIR / "all_benchmarks_latest.json"]
            general_sources.extend(sorted(benchmark.MODELS_DIR.glob("general_*.json")))
            for src in general_sources:
                try:
                    doc = json.loads(src.read_text(encoding="utf-8"))
                except Exception:
                    continue
                for m in doc.get("results", []):
                    mname = m.get("model")
                    for key, cat in m.items():
                        if not key.startswith("category_") or not isinstance(cat, dict):
                            continue
                        category = key.replace("category_", "")
                        for t in cat.get("tests", []):
                            _add_record(t, mname, category, m.get("provenance"))
            shared_sources = [shared_llm_benchmark.RESULTS_DIR / "all_shared_benchmarks_latest.json"]
            shared_sources.extend(sorted(shared_llm_benchmark.MODELS_DIR.glob("shared_*.json")))
            for src in shared_sources:
                try:
                    doc = json.loads(src.read_text(encoding="utf-8"))
                except Exception:
                    continue
                for m in doc.get("results", []):
                    mname = m.get("model")
                    for task in m.get("tasks", []):
                        _add_record(task, mname, task.get("test_category"), m.get("provenance"))
            return jsonify(
                {
                    "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "format": "learning",
                    "record_count": len(records),
                    "eligible_count": sum(1 for r in records if r["training_eligible"]),
                    "exclusion_reasons": reasons,
                    "records": records,
                }
            )

        # Aggregate every per-model general file + the latest merged snapshot.
        rows = []
        sources = []
        latest = benchmark.RESULTS_DIR / "all_benchmarks_latest.json"
        if latest.exists():
            sources.append(latest)
        sources.extend(sorted(benchmark.MODELS_DIR.glob("general_*.json")))

        for src in sources:
            try:
                with open(src) as f:
                    doc = json.load(f)
            except Exception:
                continue
            models = doc.get("results", [])
            if doc.get("per_model") and doc.get("model"):
                models = doc["results"]
            for m in models:
                mname = m.get("model")
                if model_filter and mname != model_filter:
                    continue
                for key, cat in m.items():
                    if not key.startswith("category_") or not isinstance(cat, dict):
                        continue
                    for t in cat.get("tests", []):
                        provenance = t.get("provenance") or {}
                        rows.append(
                            {
                                "model": mname,
                                "category": key.replace("category_", ""),
                                "test_id": t.get("test_id"),
                                "label": t.get("test_label"),
                                "success": bool(t.get("success")),
                                "code_quality": (t.get("code_quality") or {}).get("score"),
                                "syntax_valid": (t.get("code_quality") or {}).get("syntax_valid"),
                                "watermark": (t.get("watermark") or {}).get("score"),
                                "tokens_per_sec": cat.get("avg_tokens_per_sec"),
                                "ttft_ms": cat.get("avg_ttft_ms"),
                                "tokens_generated": cat.get("avg_tokens_generated"),
                                "last_run": t.get("last_run"),
                                "source": provenance.get("source"),
                                "harness": provenance.get("harness"),
                                "provider": provenance.get("provider"),
                                "transport": provenance.get("transport"),
                                "source_record_id": t.get("source_record_id"),
                                "training_eligible": t.get("training_eligible"),
                                "exclusion_reason": t.get("exclusion_reason"),
                            }
                        )

        if fmt == "csv":
            import csv
            import io

            buf = io.StringIO()
            cols = [
                "model",
                "category",
                "test_id",
                "label",
                "success",
                "code_quality",
                "syntax_valid",
                "watermark",
                "tokens_per_sec",
                "ttft_ms",
                "tokens_generated",
                "last_run",
                "source",
                "harness",
                "provider",
                "transport",
                "source_record_id",
                "training_eligible",
                "exclusion_reason",
            ]
            w = csv.DictWriter(buf, fieldnames=cols)
            w.writeheader()
            for r in rows:
                w.writerow(r)
            return Response(
                buf.getvalue(),
                mimetype="text/csv",
                headers={"Content-Disposition": "attachment; filename=benchmarks_export.csv"},
            )

        return jsonify(
            {
                "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "format": "json",
                "test_count": len(rows),
                "rows": rows,
            }
        )
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/benchmarks/completed", methods=["GET"])
def benchmarks_completed():
    """Return the test_ids already completed (pass or fail) for a given model.

    Used by the dashboard to pre-deselect finished tests when launching a resume run.
    """
    model = (request.args.get("model") or "").strip()
    if not model:
        return jsonify({"error": "model query param required"}), 400
    pm_file = benchmark.MODELS_DIR / f"general_{benchmark._sanitize_model_filename(model)}.json"
    completed = []
    try:
        if pm_file.exists():
            with open(pm_file) as f:
                doc = json.load(f)
            for mres in doc.get("results", []):
                for cat in mres:
                    if cat.startswith("category_"):
                        for t in mres[cat].get("tests", []):
                            tid = t.get("test_id")
                            if tid and tid not in completed:
                                completed.append(tid)
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    return jsonify({"model": model, "completed": completed})


def _purge_model_benchmarks(model: str) -> dict[str, Any]:
    """Completely purge all benchmark history, per-model files, artifacts, snapshots, and tracker entries for a model."""
    clean_model = (model or "").strip()
    if not clean_model:
        return {"removed": False, "general": False, "shared": False, "multistep": False, "snapshots_pruned": 0}

    base_no_latest = clean_model.removesuffix(":latest").removesuffix("--latest")
    variants = {
        clean_model,
        base_no_latest,
        f"{base_no_latest}:latest",
        f"{base_no_latest}--latest",
        clean_model.replace("--", ":"),
        clean_model.replace(":", "--"),
        clean_model.replace("--", "_"),
        clean_model.replace(":", "_"),
        base_no_latest.replace("--", ":"),
        base_no_latest.replace(":", "--"),
        clean_model.removesuffix(".gguf"),
        clean_model.split("/")[-1],
    }
    variants.discard("")
    sanitized_variants = {benchmark._sanitize_model_filename(v) for v in variants if v}

    def _matches_model(candidate: Any) -> bool:
        if not candidate or not isinstance(candidate, str):
            return False
        c = candidate.strip()
        return c in variants or benchmark._sanitize_model_filename(c) in sanitized_variants

    # 1. Delete per-model files and artifacts from general, SharedLLM, and MultiStep suites
    gen_removed = benchmark.delete_model_results(clean_model)
    shared_removed = shared_llm_benchmark.delete_model_results(clean_model)
    multistep_removed = False
    if multistep_benchmark.MODELS_DIR.exists():
        for pm_path in list(multistep_benchmark.MODELS_DIR.glob("multistep_*.json")):
            try:
                with open(pm_path, encoding="utf-8") as f:
                    pm_doc = json.load(f)
                pm_model = pm_doc.get("model") or ""
                if _matches_model(pm_model) or any(
                    _matches_model(r.get("model")) for r in pm_doc.get("results", []) if isinstance(r, dict)
                ):
                    pm_path.unlink()
                    multistep_removed = True
            except Exception as exc:
                app.logger.warning("Failed to inspect/remove multistep per-model file %s: %s", pm_path, exc)

    # 2. Prune from latest aggregate snapshots
    for latest_path in [
        benchmark.RESULTS_DIR / "all_benchmarks_latest.json",
        shared_llm_benchmark.RESULTS_DIR / "all_shared_benchmarks_latest.json",
        multistep_benchmark.RESULTS_DIR / "all_multistep_benchmarks_latest.json",
    ]:
        if latest_path.exists():
            try:
                with open(latest_path, encoding="utf-8") as f:
                    doc = json.load(f)
                orig_len = len(doc.get("results", []))
                doc["results"] = [
                    m for m in doc.get("results", []) if not (isinstance(m, dict) and _matches_model(m.get("model")))
                ]
                if len(doc["results"]) != orig_len:
                    if isinstance(doc.get("models_tested"), list):
                        doc["models_tested"] = [m for m in doc["models_tested"] if not _matches_model(m)]
                    elif "models_tested" in doc:
                        doc["models_tested"] = len(doc["results"])
                    with open(latest_path, "w", encoding="utf-8") as f:
                        json.dump(doc, f, indent=2, default=str)
            except Exception as exc:
                app.logger.warning("Failed to prune latest aggregate %s: %s", latest_path, exc)

    # 3. Prune from all run snapshot files across all suites
    snapshots_pruned = 0
    for res_dir in [benchmark.RESULTS_DIR, shared_llm_benchmark.RESULTS_DIR, multistep_benchmark.RESULTS_DIR]:
        if res_dir.exists():
            for snap_path in list(res_dir.glob("*.json")):
                if snap_path.name.startswith("all_"):
                    continue
                try:
                    with open(snap_path, encoding="utf-8") as f:
                        doc = json.load(f)
                    if not isinstance(doc, dict) or not isinstance(doc.get("results"), list):
                        continue
                    orig_len = len(doc["results"])
                    if orig_len == 0:
                        continue
                    doc["results"] = [
                        r for r in doc["results"] if not (isinstance(r, dict) and _matches_model(r.get("model")))
                    ]
                    if len(doc["results"]) == 0:
                        snap_path.unlink()
                        snapshots_pruned += 1
                    elif len(doc["results"]) != orig_len:
                        # Snapshot files store `models_tested` as an int count (or occasionally a list of names).
                        if isinstance(doc.get("models_tested"), list):
                            doc["models_tested"] = [m for m in doc["models_tested"] if not _matches_model(m)]
                        elif "models_tested" in doc:
                            doc["models_tested"] = len(doc["results"])
                        with open(snap_path, "w", encoding="utf-8") as f:
                            json.dump(doc, f, indent=2, default=str)
                        snapshots_pruned += 1
                except Exception as exc:
                    app.logger.warning("Failed to prune benchmark snapshot %s: %s", snap_path, exc)

    # 4. Remove from model tracker
    with contextlib.suppress(Exception):
        model_tracker.delete_model(clean_model)

    # 5. Rebuild any dependent per-model files & resync tracker
    _rebuild_per_model_files()
    with contextlib.suppress(Exception):
        model_tracker.scan_historical_benchmarks()

    return {
        "removed": bool(gen_removed or shared_removed or multistep_removed or snapshots_pruned > 0),
        "general": gen_removed,
        "shared": shared_removed,
        "multistep": multistep_removed,
        "snapshots_pruned": snapshots_pruned,
    }


@app.route("/api/benchmarks/model/<path:model>", methods=["DELETE"])
def delete_model_benchmarks(model):
    """Delete all benchmark data for a single model across general and SharedLLM suites."""
    try:
        purge_res = _purge_model_benchmarks(model)
        return jsonify(
            {
                "status": "deleted" if purge_res["removed"] else "nothing",
                "model": model,
                **purge_res,
            }
        )
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/benchmarks/clear", methods=["POST", "DELETE"])
def clear_all_benchmarks():
    """Clear all benchmark data across general and SharedLLM suites, artifacts, and tracker."""
    try:
        deleted_files = 0

        # 1. Clean general benchmark results & models
        if benchmark.RESULTS_DIR.exists():
            for f in benchmark.RESULTS_DIR.glob("*.json"):
                try:
                    f.unlink()
                    deleted_files += 1
                except Exception:
                    pass
        if benchmark.MODELS_DIR.exists():
            for f in benchmark.MODELS_DIR.glob("*.json"):
                try:
                    f.unlink()
                    deleted_files += 1
                except Exception:
                    pass
        if benchmark.ARTIFACTS_DIR.exists():
            for f in benchmark.ARTIFACTS_DIR.glob("*"):
                try:
                    f.unlink()
                    deleted_files += 1
                except Exception:
                    pass

        # 2. Clean SharedLLM benchmark results & models
        if shared_llm_benchmark.RESULTS_DIR.exists():
            for f in shared_llm_benchmark.RESULTS_DIR.glob("*.json"):
                try:
                    f.unlink()
                    deleted_files += 1
                except Exception:
                    pass
        if shared_llm_benchmark.MODELS_DIR.exists():
            for f in shared_llm_benchmark.MODELS_DIR.glob("*.json"):
                try:
                    f.unlink()
                    deleted_files += 1
                except Exception:
                    pass
        if shared_llm_benchmark.ARTIFACTS_DIR.exists():
            for f in shared_llm_benchmark.ARTIFACTS_DIR.glob("*"):
                try:
                    f.unlink()
                    deleted_files += 1
                except Exception:
                    pass

        # 3. Clean MultiStep benchmark results & models
        if multistep_benchmark.RESULTS_DIR.exists():
            for f in multistep_benchmark.RESULTS_DIR.glob("*.json"):
                try:
                    f.unlink()
                    deleted_files += 1
                except Exception:
                    pass
        if multistep_benchmark.MODELS_DIR.exists():
            for f in multistep_benchmark.MODELS_DIR.glob("*.json"):
                try:
                    f.unlink()
                    deleted_files += 1
                except Exception:
                    pass

        # 4. Reset Model Tracker
        with contextlib.suppress(Exception):
            model_tracker.clear_all()

        return jsonify(
            {
                "status": "cleared",
                "message": f"Successfully cleared all benchmark data ({deleted_files} files removed).",
                "files_removed": deleted_files,
            }
        )
    except Exception as e:
        return jsonify({"error": f"Failed to clear benchmark data: {e}"}), 500


@app.route("/api/artifacts", methods=["GET", "POST"])
def manage_artifacts():
    """List saved benchmark artifacts, or save a new artifact (overwrites on re-run)."""
    artifacts_dir = benchmark.ARTIFACTS_DIR
    try:
        if request.method == "POST":
            body = request.get_json(silent=True) or {}
            model = (body.get("model") or "").strip()
            test_id = (body.get("test_id") or "").strip()
            filename = (body.get("filename") or "").strip()
            content = body.get("content") or ""
            artifact_type = (body.get("type") or "python").strip().lower()

            if not model or not test_id or not content:
                return jsonify({"error": "model, test_id and content are required"}), 400

            sanitized_model = re.sub(r"[/:.]", "_", model)
            if not filename:
                ext = "html" if artifact_type == "html" else "py"
                filename = f"{sanitized_model}__{test_id}.{ext}"
            else:
                filename = os.path.basename(filename)

            base_name = os.path.splitext(filename)[0]
            file_path = artifacts_dir / filename

            if artifact_type == "html":
                file_path.write_text(content)
                viewer_path = file_path
            else:
                file_path.write_text(content)
                viewer_path = artifacts_dir / f"{base_name}.html"
                escaped = content.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                viewer_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Benchmark Artifact: {filename}</title>
<style>
  body {{ background:#0f172a; color:#e2e8f0; font-family:'Segoe UI',system-ui,sans-serif; margin:0; padding:24px; }}
  h1 {{ font-size:18px; color:#a5b4fc; margin:0 0 4px; }}
  .meta {{ color:#64748b; font-size:13px; margin-bottom:16px; }}
  .toolbar {{ margin-bottom:16px; }}
  .toolbar a {{ display:inline-block; background:#6366f1; color:#fff; text-decoration:none; padding:8px 16px; border-radius:6px; font-size:13px; margin-right:8px; }}
  pre {{ background:#0b1120; border:1px solid rgba(255,255,255,0.08); border-radius:8px; padding:16px; overflow:auto; font-family:'JetBrains Mono',Consolas,monospace; font-size:13px; line-height:1.5; color:#cbd5e1; }}
</style>
</head>
<body>
  <h1>Benchmark Artifact</h1>
  <div class="meta">Model: {model} &middot; Test: {test_id}</div>
  <div class="toolbar">
    <a href="/api/artifacts/{base_name}.py?download=1" download>Download .py</a>
    <a href="#" onclick="window.close();return false;">Close</a>
  </div>
  <pre>{escaped}</pre>
</body>
</html>
"""
                viewer_path.write_text(viewer_html)

            return jsonify(
                {
                    "status": "saved",
                    "filename": filename,
                    "model": model,
                    "test_id": test_id,
                    "type": artifact_type,
                    "download_url": f"/api/artifacts/{filename}?download=1",
                    "host_url": f"/api/artifacts/{viewer_path.name}",
                }
            )

        artifacts = []
        for file_path in sorted(artifacts_dir.glob("*.py"), key=lambda p: p.stat().st_mtime, reverse=True):
            artifacts.append(
                {
                    "filename": file_path.name,
                    "type": "python",
                    "size": file_path.stat().st_size,
                    "modified": file_path.stat().st_mtime,
                    "download_url": f"/api/artifacts/{file_path.name}",
                }
            )
        for file_path in sorted(artifacts_dir.glob("*.html"), key=lambda p: p.stat().st_mtime, reverse=True):
            artifacts.append(
                {
                    "filename": file_path.name,
                    "type": "html",
                    "size": file_path.stat().st_size,
                    "modified": file_path.stat().st_mtime,
                    "download_url": f"/api/artifacts/{file_path.name}",
                    "host_url": f"/api/artifacts/{file_path.name}",
                }
            )
        artifacts.sort(key=lambda a: a.get("modified", 0), reverse=True)
        return jsonify({"artifacts": artifacts})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/artifacts/<filename>", methods=["GET", "DELETE"])
def get_artifact(filename):
    """Download or delete a saved benchmark artifact."""
    try:
        if filename == "three.min.js" and request.method in ("GET", "HEAD"):
            return _serve_artifact_three_js()
        filename = os.path.basename(filename)
        file_path = benchmark.ARTIFACTS_DIR / filename
        if not file_path.exists():
            return jsonify({"error": "Artifact not found"}), 404

        if request.method == "DELETE":
            os.remove(file_path)
            return jsonify({"status": "deleted", "filename": filename})

        as_attachment = request.args.get("download", "0") == "1"
        return send_file(str(file_path.resolve()), as_attachment=as_attachment, download_name=filename)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/arcade/published", methods=["GET"])
def arcade_published():
    """List published arcade slugs + game cards (drives dashboard Publish buttons + Arcade section)."""
    try:
        from web.arcade_publish import load_curated, published_games, published_slugs

        games = published_games()
        return jsonify(
            {
                "slugs": sorted(published_slugs()),
                "curated_slugs": sorted(load_curated()),
                "games": games,
            }
        )
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/arcade/candidates", methods=["GET"])
def arcade_candidates():
    """Eligible benchmark games the admin can add to the arcade.

    The arcade is curated: every future benchmark result is discoverable here
    but nothing is published until an admin clicks Add.
    """
    try:
        from web.arcade_publish import (
            iter_eligible_game_results,
            load_curated,
            published_slugs,
            slugify,
        )
        try:
            from arcade.mobile import assess_html
        except ImportError:
            from mobile import assess_html

        curated = set(load_curated())
        published = published_slugs()
        seen: set[str] = set()
        rows = []
        for rec in iter_eligible_game_results():
            model = str(rec.get("model") or "")
            test_id = str(rec.get("test_id") or "")
            if not model or not test_id:
                continue
            slug = slugify(model, test_id)
            if slug in seen:
                continue
            seen.add(slug)
            response = str(rec.get("response") or "")
            html = response.lower()
            playable = str(rec.get("type") or "").lower() == "ui" or "<html" in html or "<!doctype" in html
            mobile = assess_html(response) if playable else {"score": 0, "ready": False}
            rows.append(
                {
                    "slug": slug,
                    "model": model,
                    "test_id": test_id,
                    "title": rec.get("label") or rec.get("test_id") or slug,
                    "category": rec.get("category") or "",
                    "label": rec.get("label") or "",
                    "type": rec.get("type"),
                    "kind": "playable" if playable else (rec.get("kind") or "code"),
                    "benchmark_score": rec.get("score") or 0,
                    "max_score": rec.get("max_score"),
                    "higher_is_better": rec.get("higher_is_better") is not False,
                    "metric": rec.get("metric") or "score",
                    "run_id": rec.get("run_id") or "",
                    "run_date": rec.get("run_date") or "",
                    "test_hash": rec.get("test_hash") or "",
                    "validation": rec.get("validation"),
                    "prompt": rec.get("prompt") or "",
                    "source_file": rec.get("source_file") or "",
                    "mobile_score": mobile["score"],
                    "mobile_ready": mobile["ready"],
                    "published": slug in published,
                    "curated": slug in curated,
                }
            )
        rows.sort(key=lambda r: (-float(r["benchmark_score"] or 0), -int(r["mobile_score"] or 0), r["title"]))
        return jsonify({"success": True, "candidates": rows, "count": len(rows)})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/arcade/ooda/status", methods=["GET"])
def arcade_ooda_status():
    try:
        from web.arcade_ooda import status

        return jsonify({"success": True, **status()})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/arcade/ooda/refresh", methods=["POST"])
def arcade_ooda_refresh():
    """Add a few top mobile-ready benchmark games without mass publishing."""
    try:
        from web.arcade_ooda import act

        return jsonify({"success": True, **act()})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/arcade/publish", methods=["POST"])
def arcade_publish():
    """Manually publish a benchmark game to the arcade (port 5001).

    Body: {model, test_id, benchmark_score?, max_score?, prompt?, run_date?,
    title?, category?, label?, type?, run_id?, test_hash?, validation?,
    higher_is_better?, metric?}. Player scores/ratings are never touched on
    republish.
    """
    try:
        from web.arcade_publish import publish_game

        body = request.get_json(force=True) or {}
        result = publish_game(
            model=(body.get("model") or "").strip(),
            test_id=(body.get("test_id") or "").strip(),
            benchmark_score=body.get("benchmark_score"),
            max_score=body.get("max_score"),
            prompt=body.get("prompt") or "",
            run_date=body.get("run_date") or "",
            title=(body.get("title") or "").strip() or None,
            category=body.get("category") or "",
            label=body.get("label") or "",
            type=body.get("type"),
            run_id=body.get("run_id") or "",
            test_hash=body.get("test_hash") or "",
            validation=body.get("validation"),
            higher_is_better=bool(body.get("higher_is_better", True)),
            metric=body.get("metric"),
        )
        return jsonify({"success": True, **result})
    except (ValueError, FileNotFoundError) as e:
        return jsonify({"success": False, "error": str(e)}), 404
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/arcade/curate", methods=["POST"])
def arcade_curate():
    """Choose whether a published game appears on the public arcade shelf.

    Hiding a game never deletes it or its player data; publish/unpublish are
    separate operations.
    """
    try:
        from web.arcade_publish import set_curated

        body = request.get_json(force=True) or {}
        slug = (body.get("slug") or "").strip()
        if not slug:
            return jsonify({"success": False, "error": "slug is required"}), 400
        curated = bool(body.get("curated", True))
        state = set_curated(slug, curated)
        return jsonify({"success": True, "slug": slug, "curated": state})
    except ValueError as e:
        return jsonify({"success": False, "error": str(e)}), 400
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/arcade/unpublish", methods=["POST"])
def arcade_unpublish():
    """Remove a game from the arcade (including its player scores). Body: {slug}."""
    try:
        from web.arcade_publish import slugify, unpublish_game

        body = request.get_json(force=True) or {}
        slug = (body.get("slug") or "").strip()
        if not body.get("slug") and body.get("model") and body.get("test_id"):
            slug = slugify(body["model"], body["test_id"])
        if not slug or "/" in slug or slug.startswith("."):
            return jsonify({"success": False, "error": "slug is required"}), 400
        removed = unpublish_game(slug)
        return jsonify({"success": True, "slug": slug, "removed": removed})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/arcade/settings", methods=["GET"])
def get_arcade_settings_api():
    """Return manual-only publishing status and the legacy score preference."""
    try:
        from web.arcade_publish import get_auto_publish_score

        stored = _read_dotenv_values(["ARCADE_AUTO_PUBLISH_SCORE"])
        live = get_auto_publish_score()
        return jsonify(
            {
                "auto_publish_enabled": False,
                "auto_publish_score": stored.get("ARCADE_AUTO_PUBLISH_SCORE"),
                "live_auto_publish_score": live,
                "needs_apply": stored.get("ARCADE_AUTO_PUBLISH_SCORE") is not None
                and abs(float(stored["ARCADE_AUTO_PUBLISH_SCORE"]) - live) > 1e-9,
            }
        )
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/arcade/settings", methods=["POST"])
def save_arcade_settings_api():
    """Save the legacy score preference without enabling automatic publishing."""
    try:
        import web.arcade_publish as arcade_publish_mod
        from online_providers import online_model_provider

        data = request.get_json() or {}
        try:
            threshold = float(str(data.get("auto_publish_score", "")).strip())
        except (TypeError, ValueError, AttributeError):
            return jsonify({"success": False, "error": "auto_publish_score must be a number (e.g. 80)"}), 400
        if not 0 <= threshold <= 100:
            return jsonify({"success": False, "error": "auto_publish_score must be between 0 and 100"}), 400

        saved = online_model_provider.save_credentials({"ARCADE_AUTO_PUBLISH_SCORE": str(threshold)})
        if not saved.get("success"):
            return jsonify(saved), 500
        os.environ["ARCADE_AUTO_PUBLISH_SCORE"] = str(threshold)
        arcade_publish_mod.AUTO_PUBLISH_SCORE = threshold
        return jsonify({"success": True, "auto_publish_score": threshold})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


# llama-server's --models-preset parser rejects keys it does not recognise and
# the container then crash-loops, so only keys that are real llama-server
# arguments may reach models.ini. Everything else a profile carries is
# harness-side configuration and lives in the <section>.profile.json overlay,
# which the proxy and the benchmark suite read alongside the ini.
#
# Key names are llama-server long options without the leading dashes, matching
# the preset format documented in llama.cpp docs/preset.md.
LLAMA_PRESET_KEYS = frozenset(
    {
        # Model, context and placement
        "model",
        "hf",
        "alias",
        "ctx-size",
        "n-gpu-layers",
        "gpu-layers",
        "ngl",
        "split-mode",
        "main-gpu",
        "tensor-split",
        "device",
        # mmap / mlock are NOT here: llama.cpp replaced --mmap/--no-mmap/--mlock
        # with --load-mode, and a preset carrying either key crash-loops the
        # router. Saving a profile now sweeps them out of the section.
        "load-mode",
        "threads",
        "threads-batch",
        "cpu-moe",
        "n-cpu-moe",
        "n-cpu-ffn",
        # GPU cache for the MoE experts n-cpu-moe keeps in RAM (0 = off), and
        # the share of cache misses the CPU computes instead of uploading
        # (--moe-cache-cpu-share, new in b12233).
        "moe-cache-mib",
        "moe-cache-cpu-share",
        "override-tensor",
        "mmproj",
        "shard",
        # Batching and slots
        "batch-size",
        "ubatch-size",
        "parallel",
        "cont-batching",
        "keep",
        # KV cache and prompt cache
        "cache-type-k",
        "cache-type-v",
        "kv-unified",
        "kv-unified-per-slot",
        "kv-offload",
        "cache-ram",
        "cache-prompt",
        "cache-reuse",
        "cache-idle-slots",
        "context-shift",
        "swa-full",
        "slot-save-path",
        "ctx-checkpoints",
        "checkpoint-min-step",
        # Attention
        "flash-attn",
        # Speculative decoding
        "spec-type",
        "spec-default",
        "spec-draft-model",
        "model-draft",
        "spec-draft-n-max",
        "spec-draft-n-min",
        "spec-draft-p-split",
        "spec-draft-p-min",
        # Reasoning. reasoning-effort, reasoning-effort-levels and
        # thinking-off-effort are deliberately NOT here: they are harness-only
        # profile values the proxy uses to choose
        # chat_template_kwargs.reasoning_effort / keep thinking on for
        # think=False, not preset llama-server flags. split_preset_settings
        # keeps them in the overlay.
        "reasoning",
        "reasoning-format",
        "reasoning-budget",
        "reasoning-preserve",
        # Chat template
        "jinja",
        "chat-template",
        "chat-template-file",
        "chat-template-kwargs",
        "prefill-assistant",
        # Sampling
        "temp",
        "temperature",
        "top-k",
        "top-p",
        "min-p",
        "typical",
        "typical-p",
        "repeat-last-n",
        "repeat-penalty",
        "presence-penalty",
        "frequency-penalty",
        "dry-multiplier",
        "dry-base",
        "dry-allowed-length",
        "dry-penalty-last-n",
        "mirostat",
        "mirostat-lr",
        "mirostat-ent",
        "seed",
        "rope-scaling",
        "rope-freq-base",
        "rope-freq-scale",
        "yarn-orig-ctx",
        "yarn-ext-factor",
        "yarn-attn-factor",
        "yarn-beta-slow",
        "yarn-beta-fast",
        "grammar",
        "grammar-file",
        "lora",
        "lora-scaled",
    }
)


def split_preset_settings(settings: dict) -> tuple[dict, dict]:
    """Split profile settings into (models.ini keys, overlay-only keys)."""
    preset = {k: v for k, v in settings.items() if k in LLAMA_PRESET_KEYS}
    harness = {k: v for k, v in settings.items() if k not in LLAMA_PRESET_KEYS}
    return preset, harness


def get_models_ini_path():
    # 1. Check ROUTER_MODELS_DIR env variable
    env_dir = os.environ.get("ROUTER_MODELS_DIR")
    if env_dir:
        p = Path(env_dir) / "models.ini"
        if p.exists():
            return p
    # 2. Check for container mount /router-models/models.ini
    container_path = Path("/router-models/models.ini")
    if container_path.exists():
        return container_path
    # 3. Fallback to host workspace directory .alpaca-router/models.ini
    base_dir = Path(__file__).resolve().parent.parent
    return base_dir / ".alpaca-router" / "models.ini"


@app.route("/api/profiles")
def get_profiles():
    """Retrieve all model profile sections from models.ini, and include standalone .profile.json overlays"""
    ini_path = get_models_ini_path()
    if not ini_path.exists():
        return jsonify({"error": f"models.ini not found at {ini_path}"}), 404
    try:
        import configparser

        config = configparser.ConfigParser(delimiters=("=",))
        config.read(str(ini_path))

        profiles = {}
        # Include [*] defaults section if present
        if config.has_section("*"):
            profiles["*"] = dict(config["*"])
            profiles["*"]["backend"] = "llama.cpp"

        def merge_companion_profiles(section_name, target_dict):
            # Load and merge in order: gguf, safetensors, profile
            for ext in [".gguf.profile.json", ".safetensors.profile.json", ".profile.json"]:
                p_path = ini_path.parent / f"{section_name}{ext}"
                if p_path.exists():
                    try:
                        with open(p_path) as pf:
                            profile_data = json.load(pf)
                            if isinstance(profile_data, dict):
                                target_dict.update(profile_data)
                    except Exception as pe:
                        print(f"Failed to merge profile {p_path}: {pe}")

        for section in config.sections():
            if section != "*":
                profiles[section] = dict(config[section])
                merge_companion_profiles(section, profiles[section])

                # Smart classification: if the section has any SD-specific parameters,
                # mark it as stable-diffusion backend instead of llama.cpp
                sd_keys = {"vae", "clip_l", "t5xxl", "llm", "llm_vision", "model_family", "gpu_layers", "threads"}
                if any(k in profiles[section] for k in sd_keys):
                    profiles[section]["backend"] = "stable-diffusion"
                else:
                    profiles[section]["backend"] = "llama.cpp"

        # Discover all *.profile.json files in the router directory
        # to ensure SD / image models (which are excluded from models.ini LLM sections)
        # can also be loaded and edited in the profiles editor UI.
        try:
            router_dir = ini_path.parent
            if router_dir.exists():
                for entry in router_dir.glob("*.profile.json"):
                    base = entry.name[:-13]  # strip ".profile.json"
                    # A standalone profile is only valid if its backing model file
                    # still exists; otherwise it is an orphan left behind by a
                    # deleted model. Skip those so stale profiles don't reappear.
                    backing = base
                    if not (backing.endswith(".gguf") or backing.endswith(".safetensors")):
                        backing = base + ".gguf"
                    if not (
                        (router_dir / backing).exists()
                        or (router_dir / (base + ".safetensors")).exists()
                        or (router_dir / base).exists()
                    ):
                        continue
                    # E.g. "qwen-vl.profile.json" -> section "qwen-vl"
                    section_name = base
                    if section_name.endswith(".gguf") or section_name.endswith(".safetensors"):
                        section_name = section_name.rsplit(".", 1)[0]
                    if section_name not in profiles:
                        profiles[section_name] = {}
                        merge_companion_profiles(section_name, profiles[section_name])

                        # Smart classification for discovered profiles
                        sd_keys = {"vae", "clip_l", "t5xxl", "llm", "llm_vision", "model_family", "gpu_layers", "threads"}
                        if any(k in profiles[section_name] for k in sd_keys):
                            profiles[section_name]["backend"] = "stable-diffusion"
                        else:
                            profiles[section_name]["backend"] = "llama.cpp"
        except Exception as pe:
            print(f"Failed to scan standalone profile JSONs: {pe}")

        return jsonify({"profiles": profiles})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/profiles/save", methods=["POST"])
def save_profile():
    """Save/update a model profile.

    For llama.cpp models this writes the ``[section]`` to ``models.ini`` and a
    companion ``<section>.profile.json`` overlay. For image/SD models (backend
    ``stable-diffusion``) the profile lives exclusively in a
    ``<section>.<ext>.profile.json`` overlay next to the router symlink, so we
    write there and deliberately do NOT touch ``models.ini`` (SD models must
    never be registered as llama.cpp LLM sections).
    """
    data = request.get_json() or {}
    section = data.get("section")
    settings = data.get("settings")
    backend = data.get("backend", "llama.cpp")
    if not section or not isinstance(settings, dict):
        return jsonify({"error": "Invalid payload: 'section' and 'settings' required"}), 400

    ini_path = get_models_ini_path()
    try:
        if backend == "stable-diffusion":
            # Persist to the canonical SD profile overlay only.
            profile_path = _resolve_sd_profile_path(ini_path.parent, section)
            existing_profile = {}
            if profile_path.exists():
                try:
                    with open(profile_path) as pf:
                        existing_profile = json.load(pf)
                except Exception:
                    pass
            for k, v in settings.items():
                if v is None or v == "":
                    existing_profile.pop(k, None)
                else:
                    existing_profile[k] = v
            if not existing_profile:
                if profile_path.exists():
                    with contextlib.suppress(Exception):
                        os.remove(profile_path)
            else:
                with open(profile_path, "w") as pf:
                    json.dump(existing_profile, pf, indent=4)
                with contextlib.suppress(Exception):
                    os.chmod(profile_path, 0o666)
            return jsonify(
                {
                    "status": "success",
                    "message": f"Successfully updated SD profile {profile_path.name}",
                }
            )

        import configparser

        config = configparser.ConfigParser(delimiters=("=",))
        config.read(str(ini_path))

        if not config.has_section(section):
            config.add_section(section)

        # Only real llama-server arguments may reach models.ini; anything else
        # would crash-loop the router on its next start. The rest of the
        # settings still persist in the .profile.json overlay written below.
        preset_settings, harness_settings = split_preset_settings(settings)
        for k, v in preset_settings.items():
            if v is True or v == "true":
                config[section][k] = "true"
            elif v is False or v == "false":
                config[section][k] = "false"
            elif v is None or v == "":
                config[section].pop(k, None)
            else:
                config[section][k] = str(v)
        # Drop harness-only keys an earlier version of this endpoint wrote into
        # the section, so saving a profile also repairs a file that would fail
        # to parse.
        for k in harness_settings:
            config[section].pop(k, None)

        # Write back to file
        with open(ini_path, "w") as f:
            config.write(f)
        with contextlib.suppress(Exception):
            os.chmod(ini_path, 0o666)

        # Write to profile.json as well so reindexing doesn't discard overrides
        if section != "*":
            try:
                profile_path = ini_path.parent / f"{section}.profile.json"
                existing_profile = {}
                if profile_path.exists():
                    try:
                        with open(profile_path) as pf:
                            existing_profile = json.load(pf)
                    except Exception:
                        pass

                for k, v in settings.items():
                    if k == "reasoning-effort-levels":
                        if isinstance(v, str):
                            parsed_levels = [p.strip() for p in v.split(",") if p.strip()]
                        elif isinstance(v, list):
                            parsed_levels = [str(p).strip() for p in v if str(p).strip()]
                        else:
                            parsed_levels = []
                        if parsed_levels:
                            existing_profile[k] = parsed_levels
                        else:
                            existing_profile.pop(k, None)
                    elif v is None or v == "":
                        existing_profile.pop(k, None)
                    else:
                        existing_profile[k] = v

                with open(profile_path, "w") as pf:
                    json.dump(existing_profile, pf, indent=4)
                with contextlib.suppress(Exception):
                    os.chmod(profile_path, 0o666)
            except Exception as pe:
                print(f"Failed to save profile json overlay: {pe}")

        return jsonify({"status": "success", "message": f"Successfully updated section [{section}]"})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


def _resolve_sd_profile_path(router_dir, section):
    """Return the canonical ``.profile.json`` path for an image/SD model section.

    SD models are stored in the router directory as ``<section>.<ext>`` symlinks
    (where ``<ext>`` is ``.gguf`` or ``.safetensors``); the proxy reads the
    companion profile as ``<symlink> + '.profile.json'``. Match that location so
    UI edits are picked up by the sd-server.
    """
    for ext in (".gguf", ".safetensors"):
        symlink = router_dir / f"{section}{ext}"
        if symlink.exists() or symlink.is_symlink():
            return router_dir / f"{section}{ext}.profile.json"
    return router_dir / f"{section}.profile.json"


@app.route("/api/profiles/delete", methods=["POST"])
def delete_profile():
    """Delete a specific model profile section from models.ini"""
    data = request.get_json() or {}
    section = data.get("section")
    if not section:
        return jsonify({"error": "Invalid payload: 'section' required"}), 400
    if section == "*":
        return jsonify({"error": "Cannot delete global defaults section [*]"}), 400

    ini_path = get_models_ini_path()
    try:
        import configparser

        config = configparser.ConfigParser(delimiters=("=",))
        config.read(str(ini_path))

        removed = False
        if config.has_section(section):
            config.remove_section(section)
            with open(ini_path, "w") as f:
                config.write(f)
            with contextlib.suppress(Exception):
                os.chmod(ini_path, 0o666)
            removed = True

        # Remove any companion profile overlays (LLM <section>.profile.json and
        # image/SD <section>.<ext>.profile.json). SD models are not in models.ini
        # but still own a profile overlay, so deletion must not 404 on them.
        removed_any_profile = False
        for cand in (
            ini_path.parent / f"{section}.profile.json",
            _resolve_sd_profile_path(ini_path.parent, section),
        ):
            try:
                if cand.exists():
                    os.remove(cand)
                    removed_any_profile = True
            except Exception as pe:
                print(f"Failed to remove profile json file: {pe}")

        if removed or removed_any_profile:
            return jsonify({"status": "success", "message": f"Successfully deleted profile [{section}]"})
        else:
            return jsonify({"error": f"Section [{section}] not found"}), 404
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/logs/download")
def download_logs():
    """Download historical proxy logs as a text file"""
    import httpx

    proxy_url = _find_proxy_url()

    if not proxy_url:
        return "Proxy server offline", 503

    try:
        with httpx.Client(timeout=5.0) as client:
            resp = client.get(f"{proxy_url}/api/logs?limit=5000")
            if resp.status_code == 200:
                log_data = resp.json().get("logs", [])
                text = "\n".join(log_data)
                return (
                    text,
                    200,
                    {
                        "Content-Type": "text/plain",
                        "Content-Disposition": "attachment; filename=alpaca_proxy_system.log",
                    },
                )
            return "Failed to fetch logs from proxy", 500
    except Exception as e:
        return f"Failed to retrieve logs: {e!s}", 500


def _restart_container_via_docker(name: str, delay_s: float = 0.0) -> tuple[bool, str]:
    """Restart a container through the Docker socket.

    The dashboard container has the socket mounted and the `docker` Python SDK
    installed (Dockerfile.web), but NOT the `docker` CLI - so a
    ``subprocess.run(["docker", ...])`` fallback raised FileNotFoundError here
    and was swallowed, which is why "Save & Restart Backend" reported success
    and then timed out in the browser.
    """
    if delay_s:
        time.sleep(delay_s)
    try:
        client = docker.from_env()
        container = client.containers.get(name)
        container.restart(timeout=30)
        return True, ""
    except Exception as e:
        return False, str(e)


@app.route("/api/proxy/restart", methods=["POST"])
def restart_proxy_services():
    """Restart llama-server (and, in the background, alpaca-proxy).

    Backs "Save & Restart Backend" in the Model Profiles editor: the editor
    writes models.ini / the profile overlay, and llama-server only reads those
    at process start, so the button is meaningless without a restart.

    llama-server is restarted synchronously through the proxy's own
    ``/admin/restart`` so it inherits the proxy's restart lock, its 15s
    cooldown, and its stop-then-verify-then-start sequence - a raw
    ``docker restart`` can race a still-running process for the GPU.

    alpaca-proxy is restarted afterwards from a background thread via the
    Docker socket: it cannot restart itself, and the HTTP response has to be
    flushed before the process serving it goes away.
    """
    import httpx

    steps: list[dict] = []

    proxy_url = _find_proxy_url()
    if not proxy_url:
        steps.append({"step": "llama-server", "ok": False, "detail": "no alpaca-proxy endpoint is reachable"})
    else:
        try:
            with httpx.Client(timeout=90.0) as client:
                resp = client.post(f"{proxy_url}/admin/restart")
            if resp.status_code == 200:
                steps.append({"step": "llama-server", "ok": True, "detail": resp.json().get("message", "restarted")})
            else:
                # Do not fall through to success: a non-200 here means the
                # button did nothing, and the caller has to be told.
                detail = resp.text.strip()[:300] or f"HTTP {resp.status_code}"
                steps.append({"step": "llama-server", "ok": False, "detail": f"proxy returned {detail}"})
        except Exception as e:
            steps.append({"step": "llama-server", "ok": False, "detail": f"proxy request failed: {e}"})

    # If the proxy could not restart llama-server, do not also bounce the proxy:
    # that would take the dashboard's only route to the model runtime offline.
    llama_ok = steps and steps[0]["ok"]
    if llama_ok:

        def restart_proxy_later():
            ok, detail = _restart_container_via_docker("alpaca-proxy", delay_s=1.0)
            if not ok:
                print(f"[proxy/restart] alpaca-proxy restart failed: {detail}")

        threading.Thread(target=restart_proxy_later, daemon=True).start()
        steps.append({"step": "alpaca-proxy", "ok": True, "detail": "restart scheduled in the background"})
    else:
        steps.append({"step": "alpaca-proxy", "ok": False, "detail": "skipped - llama-server restart did not succeed"})

    failed = [s for s in steps if not s["ok"]]
    if failed:
        return (
            jsonify(
                {
                    "status": "error",
                    "message": "Restart did not complete: " + "; ".join(f"{s['step']}: {s['detail']}" for s in failed),
                    "steps": steps,
                }
            ),
            502,
        )
    return jsonify({"status": "success", "message": "Backend restart sequence initiated.", "steps": steps})


# --- Request Monitor payloads ---------------------------------------------------------------
# A completed request entry carries its whole prompt (tens of kilobytes) plus the response and
# thinking text. Two hundred of them came to 13.7 MB, and the monitor polls every couple of
# seconds, so on a phone the download never finished and the panel stayed blank.
#
# The prompts are the point of the monitor, so they are not summarised away. The first page
# sends the newest entries in full, and every later poll asks `?since=<cursor>` and is sent
# only the entries that are new or changed. An entry's version is a per-entry logical clock,
# not a single "last updated" time, so several monitors can poll with their own cursor and
# each is told exactly what it has not seen at its current version - two open dashboards do
# not starve each other. Unchanged prompts therefore cross the wire once, not every 2 s.
_REQUEST_LIST_LIMIT_DEFAULT = 20
_REQUEST_LIST_LIMIT_MAX = 200
_REQUEST_CURSOR_PREFIX = "v1"
# Removals are remembered long enough for a monitor that missed a few polls to learn that an
# entry left the buffer (cleared, or aged out of the proxy's 200-entry ring).
_REQUEST_REMOVALS_MAX = 4000
# The same redaction the proxy applies in sanitize_prompt when it registers a request. Online
# provider entries are tracked in this process and were never sanitised, so the monitor runs it
# rather than trusting where an entry came from.
_REQUEST_REDACTIONS = (
    (re.compile(r"(sk-[a-zA-Z0-9]{20,})"), "[REDACTED_API_KEY]"),
    (re.compile(r"(AIzaSy[a-zA-Z0-9_-]{33})"), "[REDACTED_API_KEY]"),
    (
        re.compile(r"(?i)\b(pass|password|passwd|secret|key|token|auth|credentials)\s*[:=]\s*[\"']([^\"']{4,})[\"']"),
        r'\1 = "[REDACTED]"',
    ),
)


def _redact_request_text(text: str) -> str:
    """Strip credentials from prompt/response text, as alpaca-proxy's sanitize_prompt does."""
    if not text:
        return ""
    for pattern, replacement in _REQUEST_REDACTIONS:
        text = pattern.sub(replacement, text)
    return text


def _redacted_request_entry(entry: Mapping[str, Any], *, include_images: bool = False) -> dict[str, Any]:
    """One request in full (prompt, response, thinking included), redacted.

    Image bytes are replaced by a count: a prompt is tens of kilobytes, a base64 image is
    about a megabyte, and no row needs the bytes to draw its count. The inspector can still
    fetch the entry by id if it needs them.
    """
    full = dict(entry)
    for field in ("prompt", "response", "thinking"):
        value = full.get(field)
        if isinstance(value, str) and value:
            full[field] = _redact_request_text(value)
    images = full.get("images")
    if isinstance(images, list) and images:
        full["image_count"] = len(images)
        if not include_images:
            full.pop("images", None)
    return full


def _request_text_length(value: Any) -> int:
    return len(value) if isinstance(value, str) else 0


def _request_entry_signature(entry: Mapping[str, Any]) -> tuple[Any, ...]:
    """What a monitor draws for an entry, small enough to remember for every request.

    Lengths rather than contents: an active request's response grows while it streams, and
    that must count as a change, but the text is re-sent only when it really changed.
    """
    images = entry.get("images")
    return (
        entry.get("type"),
        entry.get("status"),
        entry.get("error"),
        _request_text_length(entry.get("prompt")),
        _request_text_length(entry.get("response")),
        _request_text_length(entry.get("thinking")),
        entry.get("completed_at"),
        entry.get("completion_tokens"),
        entry.get("prompt_tokens"),
        entry.get("tps"),
        entry.get("ttft_seconds"),
        entry.get("position"),
        entry.get("waiting_s"),
        entry.get("reason"),
        entry.get("priority"),
        len(images) if isinstance(images, list) else 0,
    )


# Guarded because Flask serves requests on several threads and every one of them may touch
# the versions at once.
_REQUEST_VERSION_LOCK = threading.Lock()
_REQUEST_VERSION_COUNTER = 0
_REQUEST_ENTRY_VERSIONS: dict[str, tuple[int, tuple[Any, ...]]] = {}
_REQUEST_REMOVALS: deque[tuple[int, str]] = deque(maxlen=_REQUEST_REMOVALS_MAX)


def _sync_request_versions(entries: list[Mapping[str, Any]]) -> dict[str, int]:
    """Give every new or changed entry a new logical version, and record what left the buffer."""
    global _REQUEST_VERSION_COUNTER
    versions: dict[str, int] = {}
    with _REQUEST_VERSION_LOCK:
        current_ids: set[str] = set()
        for entry in entries:
            request_id = str(entry.get("request_id") or "")
            if not request_id:
                continue
            current_ids.add(request_id)
            signature = _request_entry_signature(entry)
            known = _REQUEST_ENTRY_VERSIONS.get(request_id)
            if known is None or known[1] != signature:
                _REQUEST_VERSION_COUNTER += 1
                known = (_REQUEST_VERSION_COUNTER, signature)
                _REQUEST_ENTRY_VERSIONS[request_id] = known
            versions[request_id] = known[0]
        # Anything the proxy no longer lists has left the buffer. It gets a version of its
        # own, newer than the entry's last one, so any cursor sees the removal.
        for request_id in [rid for rid in _REQUEST_ENTRY_VERSIONS if rid not in current_ids]:
            _REQUEST_ENTRY_VERSIONS.pop(request_id, None)
            _REQUEST_VERSION_COUNTER += 1
            _REQUEST_REMOVALS.append((_REQUEST_VERSION_COUNTER, request_id))
    return versions


def _request_cursor_value() -> str:
    with _REQUEST_VERSION_LOCK:
        return f"{_REQUEST_CURSOR_PREFIX}.{_REQUEST_VERSION_COUNTER}"


def _request_cursor_since(raw: Any) -> int | None:
    """Decode ?since=. None means a full first page (absent, malformed, or from a restart)."""
    if not isinstance(raw, str) or not raw:
        return None
    prefix, _, value = raw.partition(".")
    if prefix != _REQUEST_CURSOR_PREFIX:
        return None
    try:
        since = int(value)
    except ValueError:
        return None
    with _REQUEST_VERSION_LOCK:
        counter = _REQUEST_VERSION_COUNTER
    if since < 0 or since > counter:
        # A cursor past this process's counter comes from before a restart; its versions are
        # meaningless now, so start over rather than silently claiming there is nothing new.
        return None
    return since


def _request_removed_since(since: int) -> list[str]:
    with _REQUEST_VERSION_LOCK:
        return [request_id for version, request_id in _REQUEST_REMOVALS if version > since]


def _request_timestamp(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _request_matches_query(entry: Mapping[str, Any], query: str) -> bool:
    """Case-insensitive match over model, source, id and the FULL prompt.

    The prompt is matched in full here because the search box used to filter client-side over
    prompt text; searching stays server-side so a phone never downloads the whole buffer.
    """
    if not query:
        return True
    for field in ("model", "request_source", "request_id", "prompt"):
        value = entry.get(field)
        if isinstance(value, str) and query in value.lower():
            return True
    return bool(entry.get("prompt_keeper") and query in "warmup prompt-keeper")


def _request_list_limit(raw: Any) -> int:
    try:
        limit = int(raw)
    except (TypeError, ValueError):
        return _REQUEST_LIST_LIMIT_DEFAULT
    return max(1, min(_REQUEST_LIST_LIMIT_MAX, limit))


def _find_proxy_request_detail(proxy_url: str, request_id: str) -> dict[str, Any] | None:
    """Look one request up in the proxy's live lists, then in its resubmit replay records."""
    import httpx

    with httpx.Client(timeout=3.0) as client:
        resp = client.get(f"{proxy_url}/admin/requests")
        if resp.status_code == 200:
            data = resp.json()
            for bucket in ("active_requests", "completed_requests", "queued_requests"):
                for entry in data.get(bucket) or []:
                    if isinstance(entry, Mapping) and str(entry.get("request_id")) == request_id:
                        return dict(entry)
        # The proxy keeps the prompt of finished requests for resubmission after they leave the
        # list; that record is enough for the inspector.
        replay = client.get(f"{proxy_url}/admin/resubmit/{request_id}")
        if replay.status_code == 200:
            recorded = replay.json()
            if isinstance(recorded, Mapping):
                return dict(recorded)
    return None


@app.route("/api/requests")
def get_active_requests():
    """The requests the monitor lists, in full; ?since=<cursor> sends only what changed."""
    import httpx

    limit = _request_list_limit(request.args.get("limit"))
    query = (request.args.get("q") or "").strip().lower()
    since = _request_cursor_since(request.args.get("since"))
    before = request.args.get("before")
    before_at = _request_timestamp(before) if before else None
    proxy_url = _find_proxy_url()

    if not proxy_url:
        return jsonify({"error": "Could not connect to any proxy endpoints."}), 503

    try:
        with httpx.Client(timeout=3.0) as client:
            resp = client.get(f"{proxy_url}/admin/requests")
            if resp.status_code != 200:
                return jsonify({"error": f"Proxy returned status {resp.status_code}"}), resp.status_code

            data = resp.json()
            from online_providers import get_online_requests

            online = get_online_requests()
            active = list(data.get("active_requests") or []) + list(online.get("active_requests") or [])
            completed = list(data.get("completed_requests") or []) + list(
                online.get("completed_requests") or []
            )
            # The proxy also reports work still waiting for a slot or held by a benchmark;
            # those never reach active_requests, so the monitor would otherwise show nothing
            # while a queue is backed up.
            queued = list(data.get("queued_requests") or [])
            # Merge proxy + online entries into a single time-ordered list so the newest
            # render does not put stale entries on top (online entries are appended after
            # the proxy's, not interleaved).
            active.sort(key=lambda r: r.get("started_at") or 0)
            completed.sort(key=lambda r: r.get("completed_at") or 0)

            # Versions cover every entry, before search and paging: a search must not look
            # like a hundred removals, and an entry older than the first page must still be
            # tracked so a later page or a delta can hand it over.
            versions = _sync_request_versions([*active, *queued, *completed])

            def changed(entry: Mapping[str, Any]) -> bool:
                if since is None:
                    return True
                return versions.get(str(entry.get("request_id") or ""), -1) > since

            matching_completed = [entry for entry in completed if _request_matches_query(entry, query)]

            if since is not None:
                # A delta: everything new or changed, with no page limit. The client already
                # holds the rest and asks for older entries explicitly with ?before=.
                page = [entry for entry in matching_completed if changed(entry)]
                has_more = False
            elif before_at is not None:
                older = [
                    entry
                    for entry in matching_completed
                    if _request_timestamp(entry.get("completed_at")) < before_at
                ]
                page = older[-limit:]
                has_more = len(older) > len(page)
            else:
                page = matching_completed[-limit:]
                has_more = len(matching_completed) > len(page)

            return jsonify(
                {
                    "active_requests": [
                        _redacted_request_entry(entry)
                        for entry in active
                        if changed(entry) and _request_matches_query(entry, query)
                    ],
                    "completed_requests": [_redacted_request_entry(entry) for entry in page],
                    "completed_total": len(matching_completed),
                    "queued_requests": [
                        _redacted_request_entry(entry)
                        for entry in queued
                        if changed(entry) and _request_matches_query(entry, query)
                    ],
                    "removed_ids": _request_removed_since(since) if since is not None else [],
                    "cursor": _request_cursor_value(),
                    "has_more": has_more,
                    # A `?before=` page is a continuation too: the client merges it into what
                    # it already holds instead of treating it as a fresh first page.
                    "incremental": since is not None or before_at is not None,
                    "server_context": data.get("server_context"),
                    "limit": limit,
                }
            )
    except Exception as e:
        return jsonify({"error": f"Failed to fetch requests telemetry from proxy: {e!s}"}), 500


@app.route("/api/requests/<string:request_id>")
def get_request_detail(request_id: str):
    """The full text of one request (prompt, response, thinking), redacted as the monitor shows it."""
    wanted = (request_id or "").strip()
    if not wanted:
        return jsonify({"error": "request_id is required"}), 400

    from online_providers import get_online_requests

    found: dict[str, Any] | None = None
    online = get_online_requests()
    for bucket in ("active_requests", "completed_requests"):
        for entry in online.get(bucket) or []:
            if isinstance(entry, Mapping) and str(entry.get("request_id")) == wanted:
                found = dict(entry)
                break
        if found is not None:
            break

    proxy_url = _find_proxy_url() if found is None else None
    if found is None and proxy_url:
        try:
            found = _find_proxy_request_detail(proxy_url, wanted)
        except Exception as e:
            return jsonify({"error": f"Failed to fetch request detail from proxy: {e!s}"}), 500

    if found is None:
        return jsonify({"error": "Request not found"}), 404

    # A resubmit replay record is keyed by the id in the URL; make sure the
    # response always says which request it is.
    found.setdefault("request_id", wanted)

    for field in ("prompt", "response", "thinking"):
        value = found.get(field)
        if isinstance(value, str) and value:
            found[field] = _redact_request_text(value)
    images = found.get("images")
    if isinstance(images, list) and images:
        found.setdefault("image_count", len(images))
    return jsonify(found)


@app.route("/api/requests/clear", methods=["POST"])
def clear_completed_requests():
    """Clear completed requests buffer in the proxy"""
    import httpx

    proxy_url = _find_proxy_url()

    if not proxy_url:
        return jsonify({"error": "Could not connect to any proxy endpoints."}), 503

    try:
        with httpx.Client(timeout=3.0) as client:
            resp = client.post(f"{proxy_url}/admin/requests/clear")
            if resp.status_code == 200:
                from online_providers import clear_completed_online_requests

                clear_completed_online_requests()
                return jsonify(resp.json())
            else:
                return jsonify({"error": f"Proxy returned status {resp.status_code}"}), resp.status_code
    except Exception as e:
        return jsonify({"error": f"Failed to clear requests history in proxy: {e!s}"}), 500


@app.route("/api/requests/cancel", methods=["POST"])
def cancel_stuck_request():
    """Cancel a stuck/active request in the proxy (searches all proxies)"""
    import httpx

    data = request.get_json() or {}
    request_id = data.get("request_id")

    if not request_id:
        return jsonify({"error": "request_id is required"}), 400

    from online_providers import cancel_online_request

    if request_id.startswith("online-") and cancel_online_request(request_id):
        return jsonify({"status": "cancelled", "request_id": request_id, "model": "online"})

    for url in benchmark.PROXY_SERVER_URLS:
        try:
            with httpx.Client(timeout=3.0) as client:
                resp = client.delete(f"{url}/admin/requests/{request_id}")
                if resp.status_code == 200:
                    return jsonify(resp.json())
        except Exception:
            continue

    return jsonify({"error": "Could not connect to any proxy endpoints."}), 503


@app.route("/api/requests/resubmit/<string:request_id>", methods=["POST"])
def resubmit_stuck_request(request_id):
    """Resubmit a stuck request by extracting its prompt and sending to the model (searches all proxies)"""
    import httpx

    from online_providers import get_online_requests, online_model_provider

    # Online requests live only in the in-process tracker (never reach any proxy)
    online_data = get_online_requests()
    online_req = None
    for r in online_data.get("active_requests", []) + online_data.get("completed_requests", []):
        if r.get("request_id") == request_id:
            online_req = r
            break
    if online_req is not None:
        prompt = online_req.get("prompt", "")
        model = online_req.get("model", "")
        if not prompt:
            return jsonify({"error": "Online request has no prompt to resubmit"}), 400
        try:
            result = asyncio.run(
                online_model_provider.query_online_model(
                    model_identifier=model,
                    prompt=prompt,
                    max_tokens=4000,
                    request_source="web",
                    client_ip="web",
                )
            )
            return jsonify({"status": "resubmitted", "result": result})
        except Exception as e:
            return jsonify({"error": f"Failed to resubmit online request: {e!s}"}), 500

    for url in benchmark.PROXY_SERVER_URLS:
        try:
            with httpx.Client(timeout=3.0) as client:
                # Try persistent resubmit storage first (never rotates out)
                resp = client.get(f"{url}/admin/resubmit/{request_id}")
                if resp.status_code == 200:
                    req = resp.json()
                else:
                    # Fall back to active + completed requests
                    resp = client.get(f"{url}/admin/requests")
                    if resp.status_code != 200:
                        continue
                    all_data = resp.json()
                    all_requests = all_data.get("active_requests", []) + all_data.get("completed_requests", [])
                    req = None
                    for r in all_requests:
                        if r.get("request_id") == request_id:
                            req = r
                            break

                if not req:
                    continue

                req_type = req.get("type", "unknown")
                model = req.get("model", "")
                prompt = req.get("prompt", "")

                if not prompt:
                    continue

                if req_type in ("ollama_chat", "openai_chat"):
                    import re

                    role_pattern = re.compile(r"^([A-Z_]+):\s*(.*)", re.MULTILINE)
                    matches = role_pattern.findall(prompt)

                    messages = []
                    for role, content in matches:
                        r = role.lower()
                        if r in ("system", "user", "assistant"):
                            messages.append({"role": r, "content": content})
                        else:
                            messages.append({"role": "user", "content": f"{role}: {content}"})

                    # Strip trailing assistant messages (model response stored in prompt)
                    while len(messages) > 1 and messages[-1]["role"] == "assistant":
                        messages.pop()

                    if messages:
                        body = {
                            "model": model,
                            "messages": messages,
                            "stream": False,
                            "keep_alive": -1,
                        }
                        endpoint = f"{url}/api/chat"
                    else:
                        body = {
                            "model": model,
                            "messages": [{"role": "user", "content": prompt}],
                            "stream": False,
                            "keep_alive": -1,
                        }
                        endpoint = f"{url}/api/chat"
                elif req_type == "ollama_generate":
                    body = {"model": model, "prompt": prompt, "stream": False, "keep_alive": -1}
                    endpoint = f"{url}/api/generate"
                elif req_type == "openai_generate":
                    body = {"model": model, "prompt": prompt, "stream": False, "keep_alive": -1}
                    endpoint = f"{url}/v1/completions"
                else:
                    body = {
                        "model": model,
                        "messages": [{"role": "user", "content": prompt}],
                        "stream": False,
                        "keep_alive": -1,
                    }
                    endpoint = f"{url}/api/chat"

                resp = client.post(endpoint, json=body, timeout=60.0)
                if resp.status_code != 200:
                    return jsonify({"error": f"Proxy returned status {resp.status_code}"}), resp.status_code

                result = resp.json()

                with contextlib.suppress(Exception):
                    client.delete(f"{url}/admin/requests/{request_id}")

                return jsonify({"status": "resubmitted", "result": result})
        except Exception:
            continue

    return jsonify({"error": "Request not found in any proxy"}), 404


@app.route("/api/telemetry/history")
def get_telemetry_history():
    """Fetch telemetry history for a specific model"""
    model = request.args.get("model")
    limit = request.args.get("limit", 100, type=int)

    if not model:
        # Try to find the currently active model from the proxy
        try:
            import httpx

            proxy_url = _find_proxy_url()
            if proxy_url:
                with httpx.Client(timeout=1.0) as client:
                    resp = client.get(f"{proxy_url}/admin/runtime")
                    if resp.status_code == 200:
                        model = resp.json().get("active_model")
        except Exception:
            pass

    if not model:
        model = "system_idle"

    # sanitize model name just like telemetry_monitor.py
    import re

    telemetry_dir = Path(os.getenv("TELEMETRY_DIR", "data/telemetry"))
    sanitized_model = re.sub(r"[^\w\-.\.]", "_", model)
    sanitized_model_lower = sanitized_model.lower()

    def find_telemetry_file(filename):
        """Try multiple directories and flexible matching for telemetry files."""
        candidates = [
            telemetry_dir / filename,
            Path("/app/data/telemetry") / filename,
            Path("web").parent / "data" / "telemetry" / filename,
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate
        return None

    # 1. Try exact match
    log_file = find_telemetry_file(f"{sanitized_model}.jsonl")

    # 2. Try case-insensitive match
    if log_file is None:
        log_file = find_telemetry_file(f"{sanitized_model_lower}.jsonl")

    # 3. Search all telemetry files for one containing the model name
    if log_file is None:
        for search_dir in [
            telemetry_dir,
            Path("/app/data/telemetry"),
            Path("web").parent / "data" / "telemetry",
        ]:
            if search_dir.exists():
                for f in search_dir.glob("*.jsonl"):
                    if sanitized_model_lower in f.stem.lower():
                        log_file = f
                        break
            if log_file:
                break

    if log_file is None or not log_file.exists():
        return jsonify({"model": model, "history": []})

    points = []
    skipped = 0
    try:
        with open(log_file, encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    points.append(json.loads(line))
                except ValueError:
                    # A process killed mid-append tears the record, so the next
                    # write starts inside it and the two share a line. That is
                    # expected in a log this old -- alpaca-web was OOM-killed 29
                    # times -- and it is not a reason to throw away the file. One
                    # torn line was killing 365,000 good ones. analyzer.py's
                    # load_telemetry has always skipped bad lines per line; this
                    # reader did not, so the two disagreed on the same format.
                    # Counted and reported rather than silently dropped.
                    skipped += 1
                    continue
    except OSError as e:
        # A real I/O failure (permissions, unreadable mount) is still an error;
        # bad *data* in a log is not.
        return jsonify({"error": f"Failed to read telemetry: {e!s}"}), 500
    payload = {"model": model, "history": points[-limit:]}
    if skipped:
        payload["skipped_lines"] = skipped
    return jsonify(payload)


@app.route("/api/telemetry/recommendations")
def get_telemetry_recommendations():
    """Run configuration analyzer and fetch recommendations"""
    model = request.args.get("model")
    strategy = request.args.get("strategy", "performance")

    if not model:
        # Default to currently loaded model
        try:
            import httpx

            proxy_url = _find_proxy_url()
            if proxy_url:
                with httpx.Client(timeout=1.0) as client:
                    resp = client.get(f"{proxy_url}/admin/runtime")
                    if resp.status_code == 200:
                        model = resp.json().get("active_model")
        except Exception:
            pass

    if not model:
        return jsonify(
            {
                "status": "insufficient_data",
                "model_alias": "None",
                "detected_issues": ["No active model running, and no model specified."],
                "recommendations": {},
                "explanation": "Please load a model or specify one via '?model=name'.",
            }
        )

    import re

    sanitized_model = re.sub(r"[^\w\-.\.]", "_", model)
    try:
        from analyzer import analyze_telemetry

        perf_first = strategy == "performance"
        analysis = analyze_telemetry(sanitized_model, performance_first=perf_first)
        # Merge proxy VRAM-budget step-down records: repeat offenders recommend
        # permanent profile changes (user-facing "recommendation section").
        try:
            import httpx

            proxy_url = _find_proxy_url()
            if proxy_url:
                with httpx.Client(timeout=2.0) as client:
                    resp = client.get(f"{proxy_url}/admin/vram-recommendations")
                    if resp.status_code == 200:
                        recs = resp.json().get("recommendations", {})
                        rec = recs.get(model) or recs.get(sanitized_model)
                        if rec is None:
                            for key, val in recs.items():
                                if key and (key in model or key in sanitized_model):
                                    rec = val
                                    break
                        if rec:
                            issues = analysis.setdefault("detected_issues", [])
                            issues.append(
                                f"VRAM budgeting stepped this model down {rec.get('count', 1)}x"
                                f" at load time (last budget: {rec.get('last_budget')})."
                            )
                            if rec.get("recommend"):
                                issues.append(
                                    "VRAM step-downs keep happening - lower ctx-size or use a smaller "
                                    "quant in the model profile instead of relying on runtime budgeting."
                                )
                            analysis["vram_budgeting"] = rec
        except Exception:
            pass
        return jsonify(analysis)
    except Exception as e:
        # Fallback analysis if importer/analyzer fails
        return jsonify(
            {
                "status": "error",
                "model_alias": model,
                "detected_issues": [f"Tuning analyzer engine failed: {e!s}"],
                "recommendations": {},
                "explanation": "Ensure analyzer.py is mounted correctly in the web container path.",
            }
        )


@app.route("/api/telemetry/recommendations/apply", methods=["POST"])
def apply_telemetry_recommendations():
    """Apply recommendations to the model profile overlay"""
    data = request.get_json() or {}
    model = data.get("model")
    recommendations = data.get("recommendations", {})

    if not model:
        return jsonify({"error": "model is required"}), 400
    if not recommendations:
        return jsonify({"error": "no recommendations provided"}), 400

    import re

    sanitized_model = re.sub(r"[^\w\-.\.]", "_", model)
    router_models_dir = Path(os.getenv("ROUTER_MODELS_DIR", "/router-models"))

    # 1. Delimiter-agnostic scan to find the correct GGUF file stem
    profile_stem = sanitized_model

    def clean_str(s):
        # ':' matters as much as '/', '_' and '-': the public model name is
        # family:quant and the router file is family--quant.gguf, so a name
        # that kept its colon could never match the stem the proxy reads and
        # the apply silently landed in a profile file nothing consumes.
        return s.replace("/", "").replace(":", "").replace("_", "").replace("-", "").replace(".", "").lower()

    clean_target = clean_str(model)

    target_dir = router_models_dir
    if not target_dir.exists():
        target_dir = Path("data")
        if not target_dir.exists():
            target_dir = Path("web").parent / ".alpaca-router"

    if target_dir.exists():
        for entry in target_dir.iterdir():
            if entry.suffix == ".gguf":
                clean_sec = clean_str(entry.stem)
                if (
                    clean_target in clean_sec
                    or clean_sec in clean_target
                    or clean_target.replace("latest", "") in clean_sec
                ):
                    profile_stem = entry.stem
                    break

    profile_path = target_dir / f"{profile_stem}.profile.json"

    try:
        profile_data = {}
        if profile_path.exists():
            with open(profile_path, encoding="utf-8") as f:
                profile_data = json.load(f)

        profile_data.update(recommendations)

        profile_path.parent.mkdir(parents=True, exist_ok=True)
        with open(profile_path, "w", encoding="utf-8") as f:
            json.dump(profile_data, f, indent=2)

        # Try to regenerate models.ini via puller
        try:
            from alpaca_puller import update_models_ini

            update_models_ini()
            ini_msg = "and regenerated models.ini"
        except Exception:
            ini_msg = "but could not regenerate models.ini automatically"

        return jsonify(
            {
                "status": "success",
                "message": f"Applied tuning properties for {model} {ini_msg}.",
                "applied": recommendations,
            }
        )
    except Exception as e:
        return jsonify({"error": f"Failed to apply tuning properties: {e!s}"}), 500


@app.route("/api/analyze/all")
def analyze_all_models():
    """Run resource usage analysis across all models with telemetry data.

    Compares actual VRAM/RAM/GPU utilization against current profile settings
    and returns prioritized optimization recommendations for each model.
    """
    telemetry_dir = Path(os.getenv("TELEMETRY_DIR", "data/telemetry"))
    strategy = request.args.get("strategy", "performance")

    # Every response below carries the same envelope. The error paths used to
    # return `{"error", "models": []}` where the success path returned
    # `results`, so a client reading `.results` got `undefined` on failure.
    def envelope(**overrides):
        payload = {
            "strategy": strategy,
            "models_analyzed": 0,
            "models_skipped": [],
            "results": [],
        }
        payload.update(overrides)
        return jsonify(payload)

    if not telemetry_dir.exists():
        return envelope(error="Telemetry directory not found"), 404

    try:
        from analyzer import analyze_telemetry
    except ImportError as e:
        return envelope(error=f"Analyzer module unavailable: {e}"), 500

    perf_first = strategy != "safe"
    results = []
    skipped = []

    for jsonl_file in sorted(telemetry_dir.glob("*.jsonl")):
        model_alias = jsonl_file.stem
        # Skip non-model files
        if model_alias in ("none", "system_idle", "unknown_model"):
            skipped.append(model_alias)
            continue

        try:
            analysis = analyze_telemetry(model_alias, performance_first=perf_first)

            # Skip models with no data
            if analysis.get("status") == "insufficient_data":
                skipped.append(model_alias)
                continue

            # Compute an optimization priority score for sorting:
            # Higher score = more urgent / impactful to act on
            metrics = analysis.get("metrics_summary", {})
            vram = metrics.get("vram", {})
            ram = metrics.get("system_ram", {})
            recs = analysis.get("recommendations", {})

            vram_pct = vram.get("max_pct", 0)
            vram_headroom = vram.get("headroom_mb", 0)
            ram_pct = ram.get("max_pct", 0)
            n_recommendations = len(recs)

            # Priority: critical OOM issues score highest, then optimization opportunities
            status = analysis.get("status", "ok")
            priority_score = 0
            if status == "critical":
                priority_score = 100
            elif status == "warning":
                priority_score = 60
            elif n_recommendations > 0:
                # Optimization opportunity: score based on potential gain
                # More VRAM headroom with partial GPU offload = bigger opportunity
                priority_score = min(50, int(vram_headroom / 100))

            results.append(
                {
                    "model_alias": model_alias,
                    "status": status,
                    "priority_score": priority_score,
                    "vram_summary": {
                        "total_mb": vram.get("total_mb", 0),
                        "used_mb": vram.get("max_used_mb", 0),
                        "headroom_mb": vram_headroom,
                        "max_pct": round(vram_pct, 1),
                    },
                    "ram_summary": {
                        "max_pct": round(ram_pct, 1),
                        "mean_pct": round(ram.get("mean_pct", 0), 1),
                    },
                    "gpu_util_pct": metrics.get("gpu_util_pct", {}),
                    "current_config": analysis.get("recommendations", {}),
                    "recommendations": recs,
                    "detected_issues": analysis.get("detected_issues", []),
                    "explanation": analysis.get("explanation", ""),
                    "baseline_comparison": analysis.get("baseline_comparison", {}),
                }
            )
        except Exception as e:
            app.logger.warning(f"Analysis failed for {model_alias}: {e}")
            skipped.append(model_alias)

    # Sort by priority (highest first), then by VRAM headroom descending for same priority
    results.sort(key=lambda r: (-r["priority_score"], -r["vram_summary"]["headroom_mb"]))

    return envelope(models_analyzed=len(results), models_skipped=skipped, results=results)


def _get_currently_loaded_model():
    """Return the name of the model currently loaded in the proxy, or None."""
    import httpx

    proxy_url = _find_proxy_url()
    if not proxy_url:
        return None
    try:
        with httpx.Client(timeout=3.0) as client:
            resp = client.get(f"{proxy_url}/admin/runtime")
            if resp.status_code == 200:
                loaded = resp.json().get("loaded_models", [])
                if loaded:
                    return loaded[0].get("name") or loaded[0].get("backend_model")
    except Exception:
        pass
    return None


def _model_for_writing() -> str | None:
    """The language model to write with when nobody named one: the loaded one, else the one used last.

    Straight after a picture none is loaded, because both need the cards. The one used last is the one this
    machine is set up around, so asking for it loads nothing that would not have come back anyway.
    """
    import httpx

    loaded = _get_currently_loaded_model()
    if loaded and not _reads_pictures(loaded):
        return loaded
    proxy_url = _find_proxy_url()
    if not proxy_url:
        return None
    try:
        with httpx.Client(timeout=3.0) as client:
            stats = client.get(f"{proxy_url}/admin/usage").json().get("model_stats") or {}
        known = {_canonical_model_name(m) for m in get_text_models().get_json().get("models", [])}
    except Exception:
        return None
    used = [(seen.get("last_loaded") or 0, name) for name, seen in stats.items()
            if _canonical_model_name(name) in known and not _reads_pictures(name)]
    return max(used)[1] if used else None


def _reads_pictures(model: str) -> bool:
    return any(word in model.lower() for word in VISION_MODEL_WORDS)


@app.route("/api/routing/matrix", methods=["GET", "POST"])
def get_or_post_routing_matrix():
    """GET current model capability routing matrix, or POST modifications to it"""
    matrix_file = Path("data/routing_matrix.json")
    if not matrix_file.parent.exists():
        matrix_file = Path("web").parent / "data" / "routing_matrix.json"

    # Default routing matrix template - no hardcoded models: each task starts
    # unconfigured and the routing endpoint falls back to the currently loaded
    # model until the user assigns one.
    default_matrix = {
        "fast_chat": {
            "model": None,
            "description": "Sub-second latency chat for voice assistant or general conversation.",
            "min_tps": 40.0,
            "max_ttft_ms": 250,
            "reasoning_required": False,
        },
        "complex_coding": {
            "model": None,
            "description": "Accurate syntax completions, code editing, and structural debugging.",
            "min_tps": 20.0,
            "max_ttft_ms": 500,
            "reasoning_required": False,
        },
        "reasoning": {
            "model": None,
            "description": "Deep thinking, logical reasoning, multi-step problem solving, math/science.",
            "min_tps": 15.0,
            "max_ttft_ms": 800,
            "reasoning_required": True,
        },
        "summarization": {
            "model": None,
            "description": "Document parsing, entity extraction, context summaries, and long context tasks.",
            "min_tps": 30.0,
            "max_ttft_ms": 300,
            "reasoning_required": False,
        },
    }

    if request.method == "POST":
        data = request.get_json() or {}
        try:
            matrix_file.parent.mkdir(parents=True, exist_ok=True)
            with open(matrix_file, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            return jsonify(
                {
                    "status": "success",
                    "message": "Routing matrix updated successfully.",
                    "matrix": data,
                }
            )
        except Exception as e:
            return jsonify({"error": f"Failed to save routing matrix: {e!s}"}), 500

    # GET method
    if matrix_file.exists():
        try:
            with open(matrix_file, encoding="utf-8") as f:
                matrix = json.load(f)
                return jsonify(matrix)
        except Exception:
            return jsonify(default_matrix)
    else:
        return jsonify(default_matrix)


@app.route("/api/routing/optimal")
def get_optimal_model():
    """Query endpoint for SharedLLM routing decision"""
    task = request.args.get("task", "fast_chat")
    min_tps = request.args.get("min_tps", type=float)
    max_ttft_ms = request.args.get("max_ttft_ms", type=int)
    reasoning_required = request.args.get("reasoning_required")
    if reasoning_required is not None:
        reasoning_required = reasoning_required.lower() in ("true", "1", "yes")

    # Load matrix config
    matrix_file = Path("data/routing_matrix.json")
    if not matrix_file.parent.exists():
        matrix_file = Path("web").parent / "data" / "routing_matrix.json"

    matrix = {}
    if matrix_file.exists():
        try:
            with open(matrix_file, encoding="utf-8") as f:
                matrix = json.load(f)
        except Exception:
            pass

    # Match criteria - no hardcoded defaults: use the task's configured model if
    # one is set, otherwise whatever model is currently loaded in the proxy.
    task_config = matrix.get(task, {})
    loaded_model = _get_currently_loaded_model()

    optimal_model = task_config.get("model")
    if optimal_model:
        explanation = f"Matched to configured model for task type '{task}'."
    else:
        optimal_model = loaded_model
        explanation = f"No model configured for task type '{task}'; falling back to the currently loaded model."

    # If the caller requests specific speed overrides, validate models based on benchmarks
    if optimal_model:
        try:
            from analyzer import load_latest_benchmark

            # Try loading benchmark for current optimal
            bench = load_latest_benchmark(optimal_model)
            if bench:
                tps = bench.get("avg_tokens_per_sec", 0.0)
                ttft = bench.get("avg_ttft_ms", 0)

                # If configured model fails constraints, search alternatives
                if (min_tps and tps < min_tps) or (max_ttft_ms and ttft > max_ttft_ms):
                    explanation = f"Configured model '{optimal_model}' did not meet constraints (Benchmarked: {tps} TPS, {ttft}ms TTFT). Searching fallbacks..."

                    best_model = optimal_model
                    best_score = -9999.0

                    # Check other models in benchmark directory
                    from analyzer import BENCHMARK_DIR

                    if BENCHMARK_DIR.exists():
                        for path in BENCHMARK_DIR.glob("*.json"):
                            try:
                                with open(path) as f:
                                    data = json.load(f)
                                    for res in data.get("results", []):
                                        m_tps = res.get("avg_tokens_per_sec", 0.0)
                                        m_ttft = res.get("avg_ttft_ms", 9999)
                                        m_model = res.get("model")

                                        meets_tps = (not min_tps) or (m_tps >= min_tps)
                                        meets_ttft = (not max_ttft_ms) or (m_ttft <= max_ttft_ms)

                                        score = m_tps - (m_ttft / 10.0)
                                        if meets_tps and meets_ttft and score > best_score:
                                            best_score = score
                                            best_model = m_model
                            except Exception:
                                continue

                    if best_model != optimal_model:
                        explanation += f" Routed to '{best_model}' as optimal alternative."
                        optimal_model = best_model
        except Exception as e:
            explanation += f" (Benchmark validation skipped: {e!s})"

    return jsonify(
        {
            "optimal_model": optimal_model,
            "task": task,
            "explanation": explanation,
            "fallback_model": loaded_model or optimal_model,
        }
    )


@app.route("/api/usage")
def get_model_usage():
    """Get model usage statistics from the proxy"""
    import httpx

    proxy_url = _find_proxy_url()

    if not proxy_url:
        return jsonify({"error": "Could not connect to any proxy endpoints."}), 503

    try:
        with httpx.Client(timeout=3.0) as client:
            resp = client.get(f"{proxy_url}/admin/usage")
            if resp.status_code == 200:
                return jsonify(resp.json())
            else:
                return jsonify({"error": f"Proxy returned status {resp.status_code}"}), resp.status_code
    except Exception as e:
        return jsonify({"error": f"Failed to fetch model usage stats: {e!s}"}), 500


@app.route("/api/models/switch", methods=["POST"])
def switch_model():
    """Switch to a different model via the proxy"""
    import httpx

    data = request.get_json() or {}
    model = data.get("model")
    if not model:
        return jsonify({"error": "model is required"}), 400

    proxy_url = _find_proxy_url()

    if not proxy_url:
        return jsonify({"error": "Could not connect to any proxy endpoints."}), 503

    try:
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(f"{proxy_url}/admin/models/switch", json={"model": model})
            if resp.status_code == 200:
                return jsonify(resp.json())
            else:
                return jsonify({"error": resp.text}), resp.status_code
    except Exception as e:
        return jsonify({"error": f"Failed to switch model: {e!s}"}), 500


@app.route("/api/models/unload", methods=["POST"])
def unload_model():
    """Unload a model via the proxy"""
    import httpx

    data = request.get_json() or {}
    model = data.get("model")
    if not model:
        return jsonify({"error": "model is required"}), 400

    proxy_url = _find_proxy_url()

    if not proxy_url:
        return jsonify({"error": "Could not connect to any proxy endpoints."}), 503

    try:
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(f"{proxy_url}/admin/models/unload", json={"model": model})
            if resp.status_code == 200:
                return jsonify(resp.json())
            else:
                return jsonify({"error": resp.text}), resp.status_code
    except Exception as e:
        return jsonify({"error": f"Failed to unload model: {e!s}"}), 500


@app.route("/api/vram/clear", methods=["POST"])
def clear_vram():
    """Clear VRAM via the proxy"""
    import httpx

    proxy_url = _find_proxy_url()

    if not proxy_url:
        return jsonify({"error": "Could not connect to any proxy endpoints."}), 503

    try:
        with httpx.Client(timeout=45.0) as client:
            resp = client.post(f"{proxy_url}/admin/vram/clear")
            if resp.status_code == 200:
                return jsonify(resp.json())
            else:
                return jsonify({"error": resp.text}), resp.status_code
    except Exception as e:
        return jsonify({"error": f"Failed to clear VRAM: {e!s}"}), 500


@app.route("/api/errors")
def get_model_errors():
    """Proxy to /admin/errors on the proxy - returns recent structured model error log."""
    import httpx

    model = request.args.get("model")
    error_type = request.args.get("error_type")
    limit = request.args.get("limit", "100")

    proxy_url = _find_proxy_url()

    if not proxy_url:
        # Fall back to reading the JSONL file directly if proxy is unreachable
        errors_file = Path(os.getenv("DATA_DIR", "data")) / "model_errors.jsonl"
        if not errors_file.exists():
            return jsonify({"total": 0, "error_type_counts": {}, "errors": []})
        try:
            records = []
            with open(errors_file, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        records.append(json.loads(line))
            if model:
                records = [r for r in records if model.lower() in (r.get("model") or "").lower()]
            if error_type:
                records = [r for r in records if r.get("error_type") == error_type]
            records = records[-int(limit) :][::-1]
            counts: dict = {}
            for r in records:
                t = r.get("error_type", "unknown")
                counts[t] = counts.get(t, 0) + 1
            return jsonify({"total": len(records), "error_type_counts": counts, "errors": records})
        except Exception as e:
            return jsonify({"error": f"Failed to read error log: {e!s}"}), 500

    try:
        params = {"limit": limit}
        if model:
            params["model"] = model
        if error_type:
            params["error_type"] = error_type
        with httpx.Client(timeout=5.0) as client:
            resp = client.get(f"{proxy_url}/admin/errors", params=params)
            if resp.status_code == 200:
                return jsonify(resp.json())
            else:
                return jsonify({"error": resp.text}), resp.status_code
    except Exception as e:
        return jsonify({"error": f"Failed to fetch errors: {e!s}"}), 500


@app.route("/api/errors/clear", methods=["POST"])
def clear_model_errors():
    """Clear in-memory error buffer via the proxy."""
    import httpx

    proxy_url = _find_proxy_url()

    if not proxy_url:
        return jsonify({"error": "Proxy unreachable"}), 503
    try:
        with httpx.Client(timeout=5.0) as client:
            resp = client.post(f"{proxy_url}/admin/errors/clear")
            return jsonify(resp.json())
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/models/delete", methods=["POST"])
def delete_model():
    """Delete a model and clean up blobs via the proxy"""
    import httpx

    data = request.get_json() or {}
    model = data.get("model")
    if not model:
        return jsonify({"error": "model is required"}), 400

    proxy_url = _find_proxy_url()

    if not proxy_url:
        return jsonify({"error": "Could not connect to any proxy endpoints."}), 503

    try:
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(
                f"{proxy_url}/admin/models/delete",
                json={"model": model},
                headers=get_proxy_headers(),
            )
            if resp.status_code == 200:
                response_data = dict(resp.json())
                # The model is gone from disk, so its tracker entry is stale.
                # Prune it unconditionally; if benchmark history files were kept,
                # scan_historical_benchmarks() will still surface the model as
                # "previously benchmarked" from the on-disk run snapshots.
                with contextlib.suppress(Exception):
                    model_tracker.delete_model(model)
                if data.get("remove_benchmarks"):
                    purge_info = _purge_model_benchmarks(model)
                    response_data["benchmark_results_removed"] = purge_info
                return jsonify(response_data)
            else:
                try:
                    err_msg = resp.json().get("detail", resp.text)
                except Exception:
                    err_msg = resp.text
                return jsonify({"error": err_msg}), resp.status_code
    except Exception as e:
        return jsonify({"error": f"Failed to delete model: {e!s}"}), 500


@app.route("/api/models/search", methods=["POST"])
def search_models():
    """Search for models on Ollama Registry and Hugging Face"""
    import re
    from html import unescape

    import httpx

    # Keywords that identify Stable Diffusion / image-generation models
    _SD_NAME_KEYWORDS = [
        "stable-diffusion",
        "sdxl",
        "sd1.",
        "sd2.",
        "sd3",
        "flux",
        "pony",
        "photoreal",
        "sd-",
        "illustrious",
        "diffusion",
        "imagen",
        "dalle",
        "kandinsky",
        "playground",
        "waifu-diffusion",
    ]
    _SD_HF_TAGS = {
        "diffusers",
        "stable-diffusion",
        "text-to-image",
        "image-generation",
        "stable-diffusion-xl",
        "stable-diffusion-3",
        "flux",
        "image-to-image",
    }

    def _detect_model_type(name: str, tags: list) -> str:
        """Returns 'stable-diffusion' or 'llm' based on name and HF tags."""
        name_lower = name.lower()
        if any(kw in name_lower for kw in _SD_NAME_KEYWORDS):
            return "stable-diffusion"
        if any(t in _SD_HF_TAGS for t in tags):
            return "stable-diffusion"
        return "llm"

    data = request.get_json() or {}
    query = data.get("query")
    source = data.get("source", "all")  # "ollama", "huggingface", or "all"
    type_filter = data.get("type", "all")  # "all", "llm", "stable-diffusion"

    if not query:
        return jsonify({"error": "query is required"}), 400

    results = []

    # 1. Ollama Search
    if source in ("ollama", "all"):
        try:
            url = f"https://ollama.com/search?q={query}"
            resp = httpx.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10.0)
            if resp.status_code == 200:
                html_content = resp.text
                pattern = r'href="/library/([^"]+)"[^>]*>.*?<span[^>]*>([^<]+)</span>.*?<p class="[^"]*break-words[^"]*">([^<]+)</p>'
                matches = re.findall(pattern, html_content, re.DOTALL)
                for library_name, _span_name, desc in matches:
                    clean_name = library_name.strip()
                    clean_desc = unescape(desc.strip().replace("\n", " "))
                    model_type = _detect_model_type(clean_name, [])
                    results.append(
                        {
                            "name": clean_name,
                            "description": clean_desc,
                            "source": "ollama",
                            "type": model_type,
                            "downloads": None,
                            "likes": None,
                            "tags": [],
                            "author": None,
                        }
                    )
        except Exception as e:
            print(f"Ollama search error: {e}")

    # 2. Hugging Face Search - include both GGUF (LLM) and all types (for SD)
    if source in ("huggingface", "all"):
        try:
            # Search GGUF models (primarily LLMs)
            url_gguf = f"https://huggingface.co/api/models?search={query}&filter=gguf&limit=20"
            resp_gguf = httpx.get(url_gguf, headers={"User-Agent": "Mozilla/5.0"}, timeout=10.0)

            # Also search for diffusers/SD models
            url_sd = f"https://huggingface.co/api/models?search={query}&filter=diffusers&limit=10"
            resp_sd = httpx.get(url_sd, headers={"User-Agent": "Mozilla/5.0"}, timeout=10.0)

            seen_ids: set = set()

            def _process_hf_item(model_item: dict, forced_type: str | None = None) -> dict | None:
                model_id = model_item.get("id")
                if not model_id or model_id in seen_ids:
                    return None
                seen_ids.add(model_id)
                tags = model_item.get("tags", [])
                model_type = forced_type or _detect_model_type(model_id, tags)
                downloads = model_item.get("downloads", 0)
                likes = model_item.get("likes", 0)
                author = model_item.get("author", "")
                display_tags = [
                    t for t in tags if t not in ("gguf", "diffusers", "transformers", "pytorch", "safetensors")
                ][:5]
                desc = f"Repository by {author}. Downloads: {downloads:,} | Likes: {likes:,}"
                return {
                    "name": model_id,
                    "description": desc,
                    "source": "huggingface",
                    "type": model_type,
                    "downloads": downloads,
                    "likes": likes,
                    "tags": display_tags,
                    "author": author,
                }

            if resp_gguf.status_code == 200:
                for item in resp_gguf.json():
                    entry = _process_hf_item(item)
                    if entry:
                        results.append(entry)

            if resp_sd.status_code == 200:
                for item in resp_sd.json():
                    entry = _process_hf_item(item, forced_type="stable-diffusion")
                    if entry:
                        results.append(entry)

        except Exception as e:
            print(f"Hugging Face search error: {e}")

    # 3. Precise HF Repo Lookup if query has a slash
    if source in ("huggingface", "all") and "/" in query:
        try:
            precise_url = f"https://huggingface.co/api/models/{query}"
            token = os.getenv("HUGGING_FACE_TOKEN") or os.getenv("HF_TOKEN")
            headers = {"User-Agent": "Mozilla/5.0"}
            if token:
                headers["Authorization"] = f"Bearer {token}"

            resp = httpx.get(precise_url, headers=headers, timeout=5.0)
            if resp.status_code == 200:
                model_item = resp.json()
                model_id = model_item.get("id")
                if model_id and not any(r["name"] == model_id for r in results):
                    tags = model_item.get("tags", [])
                    model_type = _detect_model_type(model_id, tags)
                    downloads = model_item.get("downloads", 0)
                    likes = model_item.get("likes", 0)
                    author = model_item.get("author", "")
                    display_tags = [
                        t for t in tags if t not in ("gguf", "diffusers", "transformers", "pytorch", "safetensors")
                    ][:5]
                    results.insert(
                        0,
                        {
                            "name": model_id,
                            "description": f"[Direct Match] Repository by {author}. Downloads: {downloads:,} | Likes: {likes:,}",
                            "source": "huggingface",
                            "type": model_type,
                            "downloads": downloads,
                            "likes": likes,
                            "tags": display_tags,
                            "author": author,
                        },
                    )
        except Exception as e:
            print(f"Precise HF lookup error: {e}")

    # Apply optional type filter
    if type_filter in ("llm", "stable-diffusion"):
        results = [r for r in results if r.get("type") == type_filter]

    return jsonify({"results": results})


@app.route("/api/models/huggingface/files", methods=["GET"])
def get_hf_files():
    """List downloadable model files (.gguf and .safetensors) in a Hugging Face repository"""
    repo = request.args.get("repo")
    if not repo:
        return jsonify({"error": "repo is required"}), 400

    import httpx

    token = os.getenv("HUGGING_FACE_TOKEN") or os.getenv("HF_TOKEN")
    headers = {"User-Agent": "Mozilla/5.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    url = f"https://huggingface.co/api/models/{repo}"
    try:
        # blobs=true makes HF return per-file `size` on siblings so the UI can
        # show download sizes; without it siblings only carry filenames.
        resp = httpx.get(url, headers=headers, timeout=15.0, params={"blobs": "true"})
        if resp.status_code != 200:
            return (
                jsonify({"error": f"Failed to fetch model info from Hugging Face: {resp.text}"}),
                resp.status_code,
            )

        model_info = resp.json()
        tags = model_info.get("tags", [])
        # Detect if this repo is a Stable Diffusion / image generation repo
        _SD_HF_TAGS = {
            "diffusers",
            "stable-diffusion",
            "text-to-image",
            "image-generation",
            "stable-diffusion-xl",
            "flux",
        }
        _SD_NAME_KW = [
            "stable-diffusion",
            "sdxl",
            "sd1.",
            "sd2.",
            "sd3",
            "flux",
            "pony",
            "photoreal",
            "sd-",
            "illustrious",
            "diffusion",
        ]
        is_sd_repo = any(t in _SD_HF_TAGS for t in tags) or any(kw in repo.lower() for kw in _SD_NAME_KW)

        siblings = model_info.get("siblings", [])
        model_files = []
        for s in siblings:
            fname = s.get("rfilename", "")
            is_gguf = fname.endswith(".gguf")
            is_safetensors = fname.endswith(".safetensors")

            # Include .gguf for all repos; include .safetensors only for SD repos
            if not is_gguf and not (is_sd_repo and is_safetensors):
                continue

            size = s.get("size")
            size_str = ""
            if size:
                size_str = f"{size / 1024**3:.2f} GB" if size > 1024**3 else f"{size / 1024**2:.1f} MB"

            file_type = "stable-diffusion" if (is_safetensors or is_sd_repo) else "llm"
            model_files.append(
                {
                    "filename": fname,
                    "size": size_str,
                    "type": file_type,
                    "format": "safetensors" if is_safetensors else "gguf",
                }
            )

        return jsonify({"files": model_files, "repo_type": "stable-diffusion" if is_sd_repo else "llm"})
    except Exception as e:
        return jsonify({"error": f"Error fetching Hugging Face files: {e!s}"}), 500


@app.route("/api/models/ollama/tags", methods=["GET"])
def get_ollama_model_tags():
    """List available tags/sizes for a model in the Ollama library"""
    model = request.args.get("model")
    if not model:
        return jsonify({"error": "model is required"}), 400

    import re

    import httpx

    url = f"https://ollama.com/library/{model}/tags"
    try:
        resp = httpx.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15.0)
        if resp.status_code != 200:
            return (
                jsonify({"error": f"Failed to fetch tags from Ollama Library: {resp.text}"}),
                resp.status_code,
            )

        html = resp.text
        # Matches href="/library/model:tag"
        pattern = rf'href="/library/{re.escape(model)}:([^"]+)"'
        tags = re.findall(pattern, html)

        # Deduplicate and keep order
        unique_tags = []
        seen = set()
        for t in tags:
            t_clean = t.strip()
            if t_clean not in seen:
                seen.add(t_clean)
                unique_tags.append(t_clean)

        # Fallback to general tag parsing if specific model name prefix did not match
        if not unique_tags:
            fallback_pattern = r'href="/library/[^"]+:([^"]+)"'
            generic_tags = re.findall(fallback_pattern, html)
            for t in generic_tags:
                t_clean = t.strip()
                if t_clean not in seen:
                    seen.add(t_clean)
                    unique_tags.append(t_clean)

        # Resolve download size per tag from the registry manifest (sum of layer
        # blobs) so the UI can show e.g. "qwen3:8b - 5.2 GB". Best-effort: any
        # failure leaves size null and the UI simply hides the badge.
        from concurrent.futures import ThreadPoolExecutor

        registry = os.getenv("OLLAMA_REGISTRY", "https://registry.ollama.ai/v2")
        auth_url_tpl = "https://ollama.com/v2/auth/token?scope=repository:{repo}:pull&service=registry.ollama.ai"

        def _manifest_size(tag: str) -> dict:
            info: dict[str, str | int | None] = {"tag": tag, "size": None, "size_bytes": None}
            # Registry repo path: official library models live under library/,
            # user-published models already carry their namespace (author/name).
            repo = model if "/" in model else f"library/{model}"
            m_url = f"{registry}/{repo}/manifests/{tag}"
            try:
                headers = {
                    "User-Agent": "Mozilla/5.0",
                    "Accept": "application/vnd.docker.distribution.manifest.v2+json",
                }
                r = httpx.get(m_url, headers=headers, timeout=10.0)
                if r.status_code == 401:
                    tok = httpx.get(auth_url_tpl.format(repo=repo), timeout=10.0)
                    tok.raise_for_status()
                    bearer = tok.json().get("token")
                    if not bearer:
                        return info
                    headers["Authorization"] = f"Bearer {bearer}"
                    r = httpx.get(m_url, headers=headers, timeout=10.0)
                if r.status_code != 200:
                    return info
                manifest = r.json()
                total = sum(int(layer.get("size") or 0) for layer in manifest.get("layers", []))
                if total <= 0:
                    return info
                info["size_bytes"] = total
                info["size"] = f"{total / 1024**3:.1f} GB" if total >= 1024**3 else f"{total / 1024**2:.0f} MB"
            except Exception:
                pass
            return info

        enriched = []
        if unique_tags:
            with ThreadPoolExecutor(max_workers=8) as pool:
                enriched = list(pool.map(_manifest_size, unique_tags))

        return jsonify({"tags": enriched})
    except Exception as e:
        return jsonify({"error": f"Error fetching Ollama model tags: {e!s}"}), 500


@app.route("/api/models/pull", methods=["POST"])
def trigger_model_pull():
    """Trigger a background pull of a model via alpaca-puller.py"""
    data = request.get_json() or {}
    model = data.get("model")
    source = data.get("source", "auto")
    local_name = data.get("local_name")
    no_resume = data.get("no_resume", False)
    companion = data.get("companion", False)

    if not model:
        return jsonify({"error": "model is required"}), 400

    with active_pulls_lock:
        if model in active_pulls:
            return (
                jsonify({"error": f"Model {model} is already being downloaded."}),
                409,
            )
        active_pulls[model] = {
            "model": model,
            "source": source,
            "local_name": local_name or "",
            "status": "running",
            "logs": [],
        }

    t = threading.Thread(target=run_puller_thread, args=(model, source, local_name, no_resume, companion), daemon=True)
    t.start()

    return jsonify(
        {
            "status": "pulling_started",
            "message": f"Started pulling model {model} in the background.",
        }
    )


@app.route("/api/models/pulls/active", methods=["GET"])
def get_active_pulls():
    """Retrieve currently active downloads and their logs"""
    with active_pulls_lock:
        return jsonify(
            {
                "active_pulls": {
                    k: {
                        "model": v["model"],
                        "source": v["source"],
                        "local_name": v.get("local_name", ""),
                        "status": v.get("status", "running"),
                        "logs": v["logs"],
                    }
                    for k, v in active_pulls.items()
                }
            }
        )


@app.route("/api/models/pulls/<model_id>/stop", methods=["POST"])
def stop_pull(model_id):
    """Stop/pause a running pull by creating a stop marker file."""
    with active_pulls_lock:
        if model_id not in active_pulls:
            return jsonify({"error": "Pull not found"}), 404
        pull = active_pulls[model_id]
        if pull.get("status") not in ("running", "paused"):
            return jsonify({"error": f"Pull is {pull.get('status', 'unknown')}, cannot stop"}), 400
        pull["status"] = "stopping"

    # Create stop marker file that alpaca-puller checks
    stop_dir = Path(os.getenv("ROUTER_MODELS_DIR", ".alpaca-router")) / ".alpaca-stop"
    stop_dir.mkdir(parents=True, exist_ok=True)
    stop_file = stop_dir / f"{model_id.replace('/', '_').replace(':', '_')}"
    stop_file.write_text(str(time.time()))
    print(f"Stop marker created: {stop_file}")

    return jsonify({"status": "stopping", "message": f"Stopping pull for {pull['model']}..."})


@app.route("/api/models/pulls/<model_id>/cancel", methods=["POST"])
def cancel_pull(model_id):
    """Cancel a pull: stop it and remove any partial downloads."""
    with active_pulls_lock:
        if model_id not in active_pulls:
            return jsonify({"error": "Pull not found"}), 404
        pull = active_pulls[model_id]
        if pull.get("status") == "cancelled":
            return jsonify({"error": "Pull already cancelled"}), 400
        pull["status"] = "cancelled"

    # Remove stop marker for this specific model to prevent interfering with future pulls
    stop_dir = Path(os.getenv("ROUTER_MODELS_DIR", ".alpaca-router")) / ".alpaca-stop"
    stop_file = stop_dir / f"{model_id.replace('/', '_').replace(':', '_')}"
    stop_file.unlink(missing_ok=True)
    print(f"Cancelled pull for {pull['model']}, partial downloads will be cleaned up on next restart.")

    return jsonify({"status": "cancelled", "message": f"Pull for {pull['model']} cancelled."})


@socketio.on("connect")
def handle_connect():
    print("Client connected")
    _hydrate_external_run()
    with active_run_lock:
        socketio.emit("sync_status", dict(active_run))


# ---------------------------------------------------------------------------
# Code sandbox terminal (Test Browser "Run" for text-based languages)
#
# On Run we spin up a short-lived Docker container (alpaca-sandbox image,
# locked down: no network, non-root, memory/pid limits) and stream a real
# Python/Node process over a SocketIO channel so the browser gets a small
# interactive terminal where multiple inputs/outputs can be exercised.
# ---------------------------------------------------------------------------
SANDBOX_IMAGE = "alpaca-sandbox:latest"
SANDBOX_TIMEOUT = 600  # seconds before a run is force-killed

_sandbox_runs: dict[str, "SandboxRun"] = {}
_sandbox_lock = threading.Lock()


def detect_language(code, lang_hint=None):
    if lang_hint in ("python", "py"):
        return "python"
    if lang_hint in ("node", "js", "javascript"):
        return "node"
    low = code.lower()
    py_score = low.count("def ") + low.count("import ") + low.count("print(") + low.count("self.")
    js_score = (
        low.count("console.log")
        + low.count("function ")
        + low.count("=>")
        + low.count("require(")
        + low.count("document.")
    )
    if py_score == 0 and js_score == 0:
        return "python"
    return "python" if py_score >= js_score else "node"


class SandboxRun:
    def __init__(self, sid, code, language, initial_input):
        self.sid = sid
        self.language = language
        self.run_id = uuid.uuid4().hex[:12]
        self.client = docker.DockerClient(base_url="unix:///var/run/docker.sock")
        self.container = None
        self.sock = None
        self.reader = None
        self.watchdog = None
        self.alive = True
        self.send_lock = threading.Lock()
        ext = "py" if language == "python" else "js"
        bin_ = "python3" if language == "python" else "node"
        try:
            self.container = self.client.containers.run(
                SANDBOX_IMAGE,
                command=["sleep", "3600"],
                detach=True,
                tty=False,
                stdin_open=True,
                network_mode="none",
                mem_limit="256m",
                pids_limit=128,
                user="sandbox",
                working_dir="/sandbox",
                environment={"PYTHONUNBUFFERED": "1", "NODE_DISABLE_COLORS": "1"},
                name=f"alpaca-sandbox-{self.run_id}",
                remove=False,
            )
            # write the code file into the container
            tar_bytes = io.BytesIO()
            with tarfile.open(fileobj=tar_bytes, mode="w") as tf:
                data = code.encode("utf-8")
                info = tarfile.TarInfo(name=f"code.{ext}")
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
            self.container.put_archive("/sandbox", tar_bytes.getvalue())
            # Run the code as an interactive exec. With socket=True the SDK
            # returns a SocketIO over the hijacked connection: it is read-only
            # for output, but the underlying socket is duplex, so writing to
            # _sock delivers stdin to the process (tty=True, raw stream).
            res = self.container.exec_run(
                [bin_, f"/sandbox/code.{ext}"],
                stdout=True,
                stderr=True,
                stdin=True,
                tty=True,
                socket=True,
                stream=False,
            )
            self.sock = res.output
            self.raw = self.sock._sock
            self.reader = threading.Thread(target=self._pump, daemon=True)
            self.reader.start()
            self.watchdog = threading.Thread(target=self._watchdog, daemon=True)
            self.watchdog.start()
            if initial_input:
                for line in initial_input.split("\n"):
                    self.send(line + "\n")
        except Exception as e:
            self._emit("sandbox_error", f"Failed to start sandbox: {e}")
            self.cleanup()

    def _pump(self):
        ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")
        try:
            while self.alive:
                data = self.sock.read(4096)
                if not data:
                    break
                text = data.decode("utf-8", "replace")
                text = text.replace("\r", "")
                text = ANSI_RE.sub("", text)
                if text:
                    self._emit("sandbox_out", text)
        except Exception as e:
            if self.alive:
                app.logger.warning(f"Sandbox pump read error: {e}")
                self._emit("sandbox_error", f"Sandbox stream error: {e}")
        finally:
            self._emit("sandbox_done", "")
            self.cleanup()

    def _watchdog(self):
        deadline = time.time() + SANDBOX_TIMEOUT
        while self.alive and time.time() < deadline:
            time.sleep(2)
        if self.alive:
            self._emit("sandbox_error", "Sandbox timed out and was stopped.")
            self.cleanup()

    def send(self, text):
        if not self.raw:
            return
        with contextlib.suppress(Exception), self.send_lock:
            self.raw.send(text.encode("utf-8", "replace"))

    def _emit(self, event, payload):
        with contextlib.suppress(Exception):
            socketio.emit(event, payload, to=self.sid)

    def cleanup(self):
        if not self.alive:
            return
        self.alive = False
        with contextlib.suppress(Exception):
            if self.raw:
                self.raw.close()
        with contextlib.suppress(Exception):
            if self.container:
                self.container.kill()
        with contextlib.suppress(Exception):
            if self.container:
                self.container.remove(force=True)
        with contextlib.suppress(Exception):
            if self.client:
                self.client.close()


@socketio.on("sandbox_run")
def on_sandbox_run(data):
    data = data or {}
    sid = request.sid
    code = data.get("code") or ""
    lang = detect_language(code, data.get("lang"))
    initial = data.get("input") or ""
    with _sandbox_lock:
        prev = _sandbox_runs.get(sid)
        if prev:
            prev.cleanup()
        run = SandboxRun(sid, code, lang, initial)
        _sandbox_runs[sid] = run
    socketio.emit("sandbox_started", {"lang": lang}, to=sid)


@socketio.on("sandbox_input")
def on_sandbox_input(data):
    data = data or {}
    sid = request.sid
    run = _sandbox_runs.get(sid)
    if run and run.alive:
        run.send(str(data.get("text") or ""))


@socketio.on("sandbox_kill")
def on_sandbox_kill():
    sid = request.sid
    with _sandbox_lock:
        run = _sandbox_runs.pop(sid, None)
    if run:
        run.cleanup()


@socketio.on("disconnect")
def handle_disconnect():
    sid = request.sid
    with _sandbox_lock:
        run = _sandbox_runs.pop(sid, None)
    if run:
        run.cleanup()


if __name__ == "__main__":
    # In external-runner mode the benchmark lives in its own container, so the
    # web process can be restarted freely.  The bridge only tails its event log.
    start_benchmark_event_bridge()
    # debug/use_reloader MUST stay off: the reloader restarts the process whenever a
    # watched .py file changes, which would kill any legacy in-process benchmark thread
    # mid-run.  Long-running benchmarks are protected by per-model incremental saves.
    socketio.run(app, host="0.0.0.0", port=5000, debug=False, use_reloader=False, allow_unsafe_werkzeug=True)
