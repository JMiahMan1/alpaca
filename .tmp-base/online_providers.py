"""
Online Model Providers integration for Alpaca LLM Benchmarks.
Supports:
1. Dynamic model discovery & live search from OpenRouter, Hugging Face, Cloudflare, OpenCode Zen / Custom OpenAI
2. API Key configuration, credential testing, and persistence
3. Execution and benchmarking of online models
4. Custom user selection persistence
"""

import asyncio
import hashlib
import json
import logging
import os
import re
import secrets
import threading
import time
import uuid
from collections import deque
from contextlib import suppress
from pathlib import Path
from typing import Any

import httpx

logger = logging.getLogger("online_providers")

# In-process tracker for online provider queries. Unlike local requests, online
# queries never touch the alpaca-proxy slot manager or llama-server, so their
# lifecycle is tracked here and merged into the web dashboard's request queue.
_online_request_lock = threading.Lock()
_active_online_requests: dict[str, dict[str, Any]] = {}
_completed_online_requests: deque[dict[str, Any]] = deque(maxlen=50)


def start_online_request(
    request_id: str,
    model: str,
    req_type: str,
    payload: dict[str, Any],
    request_source: str = "web",
    client_ip: str = "web",
) -> None:
    """Registers an in-flight online provider query for the request queue."""
    prompt_str = ""
    if "messages" in payload:
        msgs = payload["messages"]
        formatted_msgs = []
        for m in msgs:
            role = m.get("role", "user")
            content = m.get("content", "")
            formatted_msgs.append(f"{role.upper()}: {content}")
        prompt_str = "\n".join(formatted_msgs)
    elif "prompt" in payload:
        prompt_str = str(payload["prompt"])
    prompt_str = prompt_str[:2000]

    with _online_request_lock:
        _active_online_requests[request_id] = {
            "request_id": request_id,
            "model": model,
            "type": req_type,
            "started_at": time.time(),
            "prompt": prompt_str,
            "thinking": "",
            "response": "",
            "request_source": request_source,
            "client_ip": client_ip,
            "online": True,
        }


def complete_online_request(
    request_id: str,
    result: dict[str, Any],
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
) -> None:
    """Moves a finished online query into the completed queue, mirroring the proxy shape."""
    with _online_request_lock:
        req = _active_online_requests.pop(request_id, None)
    if req is None:
        return

    req["response"] = result.get("response") or ""
    req["error"] = result.get("error")
    req["success"] = bool(result.get("success"))
    req["completed_at"] = time.time()
    req["duration_seconds"] = round(req["completed_at"] - req["started_at"], 2)

    tokens = completion_tokens or int(result.get("tokens_generated") or 0)
    req["completion_tokens_estimated"] = bool(not tokens and req["response"])
    req["prompt_tokens_estimated"] = bool(not prompt_tokens and req.get("prompt"))
    if not tokens and req["response"]:
        tokens = max(1, int(len(req["response"]) / 4))
    req["completion_tokens"] = tokens
    if not prompt_tokens and req.get("prompt"):
        prompt_tokens = max(1, int(len(req["prompt"]) / 4))
    req["prompt_tokens"] = prompt_tokens

    if req["duration_seconds"] > 0:
        req["tps"] = round(tokens / req["duration_seconds"], 2)
    else:
        req["tps"] = 0.0
    req["ttft_seconds"] = None

    with _online_request_lock:
        _completed_online_requests.append(req)


def cancel_online_request(request_id: str) -> bool:
    """Removes an active online query (cannot abort the HTTP call, just drops it from the queue)."""
    with _online_request_lock:
        return _active_online_requests.pop(request_id, None) is not None


def clear_completed_online_requests() -> int:
    """Clears the completed online query buffer."""
    with _online_request_lock:
        count = len(_completed_online_requests)
        _completed_online_requests.clear()
    return count


def get_online_requests() -> dict[str, list[dict[str, Any]]]:
    """Returns the current online query queue (active + completed)."""
    with _online_request_lock:
        return {
            "active_requests": list(_active_online_requests.values()),
            "completed_requests": list(_completed_online_requests),
        }


def _make_request_id(model_identifier: str) -> str:
    """Builds a stable request id for an online query (uuid, `online`-prefixed to avoid colliding with proxy ids)."""
    return f"online-{uuid.uuid4().hex}"


PROVENANCE_SCHEMA_VERSION = 1
LEARNING_POLICY_EXCLUDED = "excluded_by_default"
LEARNING_POLICY_SHARED = "shared_llm_success_only"


def utc_timestamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def make_run_id(prefix: str = "run") -> str:
    return f"{prefix}-{uuid.uuid4().hex}"


def make_source_record_id(run_id: str, record_id: str) -> str:
    return f"{run_id}:{record_id}"


def canonical_hash(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(encoded).hexdigest()


def _split_provider(model_identifier: str) -> tuple[str | None, str]:
    if ":" in model_identifier:
        prefix, _, native = model_identifier.partition(":")
        return prefix or None, native or model_identifier
    return None, model_identifier


def build_provenance(
    *,
    model: str,
    source: str,
    harness: str,
    transport: str,
    run_id: str | None = None,
    harness_version: str | None = None,
    provider: str | None = None,
    model_revision: str | None = None,
    prompt_hash: str | None = None,
    test_hash: str | None = None,
    environment: str | None = None,
    tool_policy: str | None = None,
    reasoning_mode: str | None = None,
    learning_policy: str = LEARNING_POLICY_EXCLUDED,
    limits: dict[str, Any] | None = None,
    attempts: int = 1,
    started_at: str | None = None,
    finished_at: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    parsed_provider, native_model = _split_provider(model)
    provenance: dict[str, Any] = {
        "schema_version": PROVENANCE_SCHEMA_VERSION,
        "source": source,
        "harness": harness,
        "harness_version": harness_version,
        "provider": provider if provider is not None else parsed_provider,
        "model": model,
        "model_revision": model_revision or native_model,
        "transport": transport,
        "prompt_hash": prompt_hash,
        "test_hash": test_hash,
        "environment": environment,
        "tool_policy": tool_policy,
        "reasoning_mode": reasoning_mode,
        "learning_policy": learning_policy,
        "limits": dict(limits or {}),
        "attempts": attempts,
        "run_id": run_id or make_run_id("run"),
        "started_at": started_at or utc_timestamp(),
        "finished_at": finished_at,
    }
    if extra:
        provenance.update(extra)
    return provenance


def build_learning_record(
    result: dict[str, Any],
    provenance: dict[str, Any] | None = None,
    eligible: bool | None = None,
    exclusion_reason: str | None = None,
) -> dict[str, Any]:
    prov = dict(provenance or result.get("provenance") or {})
    response = result.get("response")
    success = bool(result.get("success"))
    repaired = bool(result.get("repaired"))
    policy = prov.get("learning_policy") or LEARNING_POLICY_EXCLUDED
    if eligible is None:
        eligible = bool(success and response and not repaired and policy == LEARNING_POLICY_SHARED)
        if eligible:
            exclusion_reason = None
        elif exclusion_reason is None:
            if not success:
                exclusion_reason = "failed_grader"
            elif not response:
                exclusion_reason = "empty_response"
            elif repaired:
                exclusion_reason = "repaired_output"
            else:
                exclusion_reason = "policy_excludes_source"
    record_id = result.get("test_id") or result.get("id") or "record"
    run_id = str(prov.get("run_id") or result.get("run_id") or "unknown-run")
    return {
        "source_record_id": result.get("source_record_id") or make_source_record_id(run_id, str(record_id)),
        "provenance": prov,
        "model": result.get("model") or prov.get("model"),
        "test_id": result.get("test_id") or result.get("id"),
        "category": result.get("test_category") or result.get("category"),
        "prompt": result.get("prompt"),
        "response": response,
        "labels": {
            "test_label": result.get("test_label"),
            "test_hash": result.get("test_hash"),
            "type": result.get("type"),
            "expected": result.get("expected"),
        },
        "grader": {
            "success": success,
            "score": result.get("score"),
            "functional_pass": result.get("functional_pass"),
            "code_ran": result.get("code_ran"),
            "lint_passed": result.get("lint_passed"),
            "error": result.get("error"),
            "code_error": result.get("code_error"),
            "validation": result.get("validation"),
            "run_count": result.get("run_count"),
            "fail_count": result.get("fail_count"),
            "last_run": result.get("last_run"),
        },
        "training_eligible": bool(eligible),
        "exclusion_reason": exclusion_reason,
    }


def _opencode_cli_available() -> bool:
    """True when the local `opencode` binary is on PATH (required for opencode: models)."""
    import shutil

    return shutil.which("opencode") is not None


def _cline_cli_available() -> bool:
    """True when the local `cline` binary is on PATH (required for cline: harness models)."""
    import shutil

    return shutil.which(os.getenv("CLINE_BIN") or "cline") is not None


def _parse_claude_harness_output(stdout: str, stderr: str) -> dict[str, Any]:
    """Parse `claude --output-format json` (one result object) into result fields."""
    text = (stdout or "").strip()
    data: Any = None
    for line in reversed(text.splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            data = json.loads(line)
        except Exception:
            continue
        break
    if data is None and text:
        try:
            data = json.loads(text)
        except Exception:
            data = None
    if not isinstance(data, dict):
        return {
            "response": text or None,
            "thinking": None,
            "finish_reason": "stop" if text else None,
            "tokens_generated": max(1, len(text) // 4) if text else 0,
            "error": None,
        }
    raw_result = data.get("result")
    content = str(raw_result) if raw_result not in (None, "") else ""
    raw_usage = data.get("usage")
    usage: dict = raw_usage if isinstance(raw_usage, dict) else {}
    tokens = 0
    with suppress(TypeError, ValueError):
        tokens = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
    subtype = str(data.get("subtype") or "")
    errors = data.get("errors")
    is_error = bool(data.get("is_error")) or subtype.startswith("error")
    error = None
    if is_error:
        if isinstance(errors, list) and errors:
            error = "; ".join(str(item) for item in errors)
        else:
            error = content or subtype or "claude harness reported an error"
    return {
        "response": content or None,
        "thinking": None,
        "finish_reason": data.get("stop_reason"),
        "tokens_generated": tokens,
        "error": error,
    }


def _parse_codex_harness_output(stdout: str, stderr: str) -> dict[str, Any]:
    """Parse `codex exec --json` JSONL: last agent_message text plus turn usage/errors."""
    content = ""
    tokens = 0
    finish: str | None = None
    error: str | None = None
    for line in (stdout or "").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            evt = json.loads(line)
        except Exception:
            continue
        if not isinstance(evt, dict):
            continue
        etype = evt.get("type")
        if etype == "item.completed":
            raw_item = evt.get("item")
            item: dict = raw_item if isinstance(raw_item, dict) else {}
            if item.get("type") == "agent_message" and item.get("text"):
                content = str(item["text"])
        elif etype == "turn.completed":
            raw_usage = evt.get("usage")
            usage: dict = raw_usage if isinstance(raw_usage, dict) else {}
            with suppress(TypeError, ValueError):
                tokens = int(usage.get("output_tokens") or usage.get("completion_tokens") or tokens)
            reason = evt.get("finish_reason") or evt.get("stop_reason")
            if reason:
                finish = str(reason)
        elif etype in ("error", "turn.failed") and not error:
            err = evt.get("error") or evt.get("message") or etype
            if isinstance(err, dict):
                err = err.get("message") or err.get("detail") or str(err)
            error = str(err)
    if not content:
        fallback = (stdout or "").strip()
        if fallback and not fallback.startswith("{"):
            content = fallback
    return {
        "response": content or None,
        "thinking": None,
        "finish_reason": finish or ("stop" if content else None),
        "tokens_generated": tokens,
        "error": error,
    }


def _parse_deepseek_harness_output(stdout: str, stderr: str) -> dict[str, Any]:
    """Parse `dsh --profile headless` plain-text stdout into result fields."""
    content = (stdout or "").strip()
    return {
        "response": content or None,
        "thinking": None,
        "finish_reason": "stop" if content else None,
        "tokens_generated": max(1, len(content) // 4) if content else 0,
        "error": None,
    }


def _parse_pi_harness_output(stdout: str, stderr: str) -> dict[str, Any]:
    """Parse `pi --mode json` JSONL defensively; fall back to raw stdout."""
    chunks: list[str] = []
    final_text = ""
    tokens = 0
    finish: str | None = None
    error: str | None = None
    for line in (stdout or "").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            evt = json.loads(line)
        except Exception:
            continue
        if not isinstance(evt, dict):
            continue
        for key in ("text", "content", "message", "result"):
            if key not in evt:
                continue
            value = evt.get(key)
            if isinstance(value, dict):
                value = value.get("content") or value.get("text")
            if isinstance(value, list):
                value = "".join(str(p.get("text", "") if isinstance(p, dict) else p) for p in value)
            if isinstance(value, str) and value.strip():
                if key in ("message", "result"):
                    final_text = value
                else:
                    chunks.append(value)
                break
        raw_usage = evt.get("usage")
        usage: dict = raw_usage if isinstance(raw_usage, dict) else {}
        with suppress(TypeError, ValueError):
            tokens = int(usage.get("output_tokens") or usage.get("completion_tokens") or tokens)
        reason = evt.get("finish_reason") or evt.get("stop_reason")
        if reason:
            finish = str(reason)
        if evt.get("error") and not error:
            err = evt.get("error")
            if isinstance(err, dict):
                err = err.get("message") or str(err)
            error = str(err)
    content = (final_text or "".join(chunks)).strip()
    if not content:
        fallback = (stdout or "").strip()
        if fallback and not fallback.startswith("{"):
            content = fallback
    if not tokens and content:
        tokens = max(1, len(content) // 4)
    return {
        "response": content or None,
        "thinking": None,
        "finish_reason": finish or ("stop" if content else None),
        "tokens_generated": tokens,
        "error": error,
    }


def _claude_harness_args(model_name: str, prompt: str, container: bool) -> list[str]:
    args = ["--bare", "-p", prompt, "--output-format", "json", "--permission-mode", "dontAsk"]
    model = (model_name or "").strip()
    if model and model != "default":
        args += ["--model", model]
    return args


def _codex_harness_args(model_name: str, prompt: str, container: bool) -> list[str]:
    args = ["exec", "--json", "--skip-git-repo-check", "--sandbox", "workspace-write"]
    model = (model_name or "").strip()
    if model and model != "default":
        args += ["--model", model]
    args += ["--", prompt]
    return args


def _deepseek_harness_args(model_name: str, prompt: str, container: bool) -> list[str]:
    return ["--profile", "headless", "--", prompt]


def _pi_harness_args(model_name: str, prompt: str, container: bool) -> list[str]:
    args = ["--mode", "json", "--print", prompt]
    model = (model_name or "").strip()
    if model and model != "default":
        args += ["--model", model]
    return args


# Agent-harness providers. Each shell out to a native agent CLI - run locally or
# in an ephemeral Docker container - and return the same result dict as the HTTP
# providers. `data_mount_env` points the CLI's state directory at /data inside
# the container; `models_env` is an optional comma-separated model list used by
# `fetch_live_models` when the CLI exposes no catalog of its own.
AGENT_HARNESS_SPECS: dict[str, dict[str, Any]] = {
    "claude": {
        "label": "Claude Code",
        "binary": "claude",
        "bin_env": "CLAUDE_BIN",
        "docker_image_env": "CLAUDE_DOCKER_IMAGE",
        "container_binary": "claude",
        "data_dir_env": "CLAUDE_DATA_DIR",
        "data_mount_env": "HOME",
        "key_env": "ANTHROPIC_API_KEY",
        "extra_env": (),
        "models_env": "CLAUDE_MODELS",
        "build_args": _claude_harness_args,
        "parse": _parse_claude_harness_output,
    },
    "codex": {
        "label": "Codex CLI",
        "binary": "codex",
        "bin_env": "CODEX_BIN",
        "docker_image_env": "CODEX_DOCKER_IMAGE",
        "container_binary": "codex",
        "data_dir_env": "CODEX_DATA_DIR",
        "data_mount_env": "CODEX_HOME",
        "key_env": "CODEX_API_KEY",
        "extra_env": (),
        "models_env": "CODEX_MODELS",
        "build_args": _codex_harness_args,
        "parse": _parse_codex_harness_output,
    },
    "deepseek": {
        "label": "DeepSeek CLI",
        "binary": "dsh",
        "bin_env": "DEEPSEEK_BIN",
        "docker_image_env": "DEEPSEEK_DOCKER_IMAGE",
        "container_binary": "dsh",
        "data_dir_env": "DEEPSEEK_DATA_DIR",
        "data_mount_env": "HOME",
        "key_env": "DEEPSEEK_API_KEY",
        "extra_env": ("DEEPSEEK_BASE_URL",),
        "models_env": "DEEPSEEK_MODELS",
        "build_args": _deepseek_harness_args,
        "parse": _parse_deepseek_harness_output,
    },
    "pi": {
        "label": "Pi CLI",
        "binary": "pi",
        "bin_env": "PI_BIN",
        "docker_image_env": "PI_DOCKER_IMAGE",
        "container_binary": "pi",
        "data_dir_env": "PI_DATA_DIR",
        "data_mount_env": "XDG_DATA_HOME",
        "key_env": None,
        "extra_env": (),
        "models_env": "PI_MODELS",
        "build_args": _pi_harness_args,
        "parse": _parse_pi_harness_output,
    },
}

_HARNESS_ALIASES = {
    "claude-code": "claude",
    "codex-cli": "codex",
    "deepseek-cli": "deepseek",
    "dsh": "deepseek",
    "pi-cli": "pi",
}


def _harness_env_vars(spec: dict[str, Any]) -> tuple[str, ...]:
    return tuple(key for key in (spec.get("key_env"), *spec.get("extra_env", ())) if key)


def _harness_cli_available(name: str) -> bool:
    """True when the harness's native CLI binary is on PATH (required for `name:` models)."""
    import shutil

    spec = AGENT_HARNESS_SPECS[name]
    return shutil.which(os.getenv(spec["bin_env"]) or spec["binary"]) is not None


def _harness_configured(name: str) -> bool:
    """True when the harness CLI is installed or its Docker image env var is set."""
    spec = AGENT_HARNESS_SPECS[name]
    return _harness_cli_available(name) or bool((os.getenv(spec["docker_image_env"]) or "").strip())


def build_agent_harness_cmd(
    name: str,
    model_name: str,
    prompt: str,
    *,
    container: bool,
    docker_image: str = "",
    data_dir: str = "",
    env: dict[str, str] | None = None,
) -> list[str]:
    """Build the argv for a native or Dockerized agent-harness run."""
    spec = AGENT_HARNESS_SPECS[name]
    args = spec["build_args"]((model_name or "").strip(), prompt, container)
    source = env if env is not None else os.environ
    if not container:
        return [source.get(spec["bin_env"]) or spec["binary"], *args]
    cmd = ["docker", "run", "--rm", "--network", "host", "-i"]
    for key in _harness_env_vars(spec):
        value = source.get(key)
        if value:
            cmd += ["-e", f"{key}={value}"]
    if data_dir:
        cmd += ["-v", f"{data_dir}:/data"]
        mount_env = spec.get("data_mount_env")
        if mount_env:
            cmd += ["-e", f"{mount_env}=/data"]
    cmd += [docker_image, spec["container_binary"], *args]
    return cmd


async def _query_harness_cli(
    name: str,
    model_name: str,
    prompt: str,
    max_tokens: int = 4000,
    temperature: float = 0.2,
    request_timeout: float = 600.0,
    start_t: float | None = None,
) -> dict[str, Any]:
    """Run an agent harness natively, or in an ephemeral Docker container.

    Native mode runs when the harness binary is on PATH; otherwise the image
    named by the harness's Docker env var (e.g. ``CLAUDE_DOCKER_IMAGE``) runs as
    ``docker run --rm --network host -i``. Either way the returned dict matches
    every other online provider, so Alpaca persistence is unchanged.
    """
    import asyncio
    import shutil

    spec = AGENT_HARNESS_SPECS[name]
    label = spec["label"]
    native_bin = os.getenv(spec["bin_env"]) or spec["binary"]
    docker_image = (os.getenv(spec["docker_image_env"]) or "").strip()
    data_dir = (os.getenv(spec["data_dir_env"]) or "").strip()

    def failure(message: str) -> dict[str, Any]:
        return {
            "success": False,
            "latency": time.time() - (start_t or time.time()),
            "response": None,
            "thinking": None,
            "finish_reason": None,
            "tokens_generated": 0,
            "error": message,
        }

    if shutil.which(native_bin):
        container = False
    elif docker_image:
        if not shutil.which("docker"):
            return failure(f"{spec['docker_image_env']} is set but docker is not available on PATH.")
        container = True
    else:
        raise RuntimeError(
            f"{label} CLI not found on PATH. Install the {spec['binary']} CLI, set {spec['bin_env']}, "
            f"or set {spec['docker_image_env']} to run the harness in a container."
        )

    cmd = build_agent_harness_cmd(
        name, model_name, prompt, container=container, docker_image=docker_image, data_dir=data_dir
    )
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=request_timeout)
        except TimeoutError:
            with suppress(ProcessLookupError):
                proc.kill()
            await proc.wait()
            return failure(f"{label} harness timed out after {request_timeout:.0f}s (model={model_name}).")
    except Exception as exc:
        return failure(f"Failed to launch {label} harness: {exc}")

    stdout = (stdout_b or b"").decode("utf-8", errors="replace")
    stderr = (stderr_b or b"").decode("utf-8", errors="replace")
    latency = time.time() - (start_t or time.time())
    parsed = spec["parse"](stdout, stderr) or {}
    content = str(parsed.get("response") or "").strip()
    error = parsed.get("error")
    tokens = 0
    with suppress(TypeError, ValueError):
        tokens = int(parsed.get("tokens_generated") or 0)
    if proc.returncode not in (0, None) and not content and not error:
        err_tail = (stderr or stdout).strip()[-400:]
        error = f"{label} harness failed (exit {proc.returncode}): {err_tail or 'no output'}"
    if not error and not content:
        detail = (stderr or "").strip()[-400:]
        error = f"{label} harness returned empty text (model={model_name}). {detail}".strip()
    if not error and tokens <= 0:
        tokens = max(1, len(content) // 4)
    return {
        "success": not error and bool(content),
        "latency": latency,
        "response": content or None,
        "thinking": parsed.get("thinking") or None,
        "finish_reason": parsed.get("finish_reason"),
        "tokens_generated": tokens,
        "error": error,
    }


def _opencode_zen_project_id() -> str:
    """Derives the x-opencode-project id the CLI would send for this repo.

    Mirrors opencode's ProjectInfo: sha1 of "git-remote:<owner>/<repo>" from the
    nearest git remote, else the first root commit hash, else "global".
    """
    try:
        import subprocess

        remote = subprocess.run(
            ["git", "remote", "get-url", "origin"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if remote.returncode == 0 and remote.stdout.strip():
            url = remote.stdout.strip()
            for prefix in ("https://", "http://", "git@", "ssh://git@"):
                url = url.removeprefix(prefix)
            url = url.rstrip("/").removesuffix(".git")
            return hashlib.sha1(f"git-remote:{url}".encode()).hexdigest()
    except Exception:
        pass
    return "global"


def _opencode_zen_headers(api_key: str | None = None) -> dict[str, str]:
    """Builds the x-opencode-* headers the opencode CLI sends to OpenCode Zen.

    Zen's free-tier limiter attributes traffic by these headers; plain API calls
    without them are treated as unattributed raw traffic and get HTTP 429.
    """
    session_id = "ses_" + secrets.token_hex(13)
    request_id = "msg_" + secrets.token_hex(13)
    headers = {
        "Content-Type": "application/json",
        "x-opencode-project": _opencode_zen_project_id(),
        "x-opencode-session": session_id,
        "x-opencode-request": request_id,
        "x-opencode-client": "cli",
        "User-Agent": "opencode/1.18.18",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


class OnlineModelProvider:
    """Manages connections, live discovery, credentials, and queries to online LLM providers.

    All model discovery is 100% dynamic and pulled live on-demand via remote provider APIs.
    """

    def __init__(self):
        self._selected_models_file = Path("data/online_models_selected.json")
        self._cached_live_models: dict[str, list] = {}
        self.reload_credentials()

    def reload_credentials(self) -> None:
        """Reload credentials from .env and environment.

        Each value is read from a single source with no fallback or empty-string
        default; a missing value stays None so callers can surface a clear
        configuration error instead of silently substituting an empty value.
        """
        self._load_dotenv_if_present()
        self.alpaca_api_key = os.getenv("ALPACA_API_KEY")
        self.openrouter_api_key = os.getenv("OPENROUTER_API_KEY")
        self.huggingface_token = os.getenv("HUGGING_FACE_TOKEN")
        self.cloudflare_api_token = os.getenv("CLOUDFLARE_API_TOKEN")
        self.cloudflare_account_id = os.getenv("CLOUDFLARE_ACCOUNT_ID")
        self.opencode_zen_api_key = os.getenv("OPENCODE_ZEN_API_KEY")
        self.opencode_zen_base_url = os.getenv("OPENCODE_ZEN_BASE_URL")
        self.groq_api_key = os.getenv("GROQ_API_KEY")
        self.orcarouter_api_key = os.getenv("ORCAROUTER_API_KEY")
        self.gemini_api_key = os.getenv("GEMINI_API_KEY")
        self.cline_api_key = os.getenv("CLINE_API_KEY")
        self.cline_bin = os.getenv("CLINE_BIN")

    @staticmethod
    def generate_alpaca_token() -> str:
        """Generates a secure Alpaca Bearer token."""
        import secrets

        return f"alpaca-sk-{secrets.token_hex(20)}"

    @staticmethod
    def _find_dotenv_path() -> Path | None:
        candidates = [Path.cwd() / ".env", Path(__file__).resolve().parent / ".env", Path("/app/.env")]
        for p in candidates:
            if p.is_file():
                return p
        return None

    def _load_dotenv_if_present(self) -> None:
        """Helper to load .env into os.environ if present on disk."""
        p = self._find_dotenv_path()
        if p and p.is_file():
            try:
                with open(p, encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line and not line.startswith("#") and "=" in line:
                            k, _, v = line.partition("=")
                            k = k.strip()
                            v = v.strip().strip("\"'")
                            os.environ[k] = v
            except Exception:
                pass

    def save_credentials(self, keys: dict[str, str]) -> dict[str, Any]:
        """Save API credentials to .env file and update runtime environment."""
        p = self._find_dotenv_path() or (Path.cwd() / ".env")
        current_env: dict[str, str] = {}
        if p.exists():
            try:
                with open(p, encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line and not line.startswith("#") and "=" in line:
                            k, _, v = line.partition("=")
                            current_env[k.strip()] = v.strip().strip("\"'")
            except Exception:
                pass

        # Update environment
        for key, val in keys.items():
            if val is not None:
                current_env[key] = val
                os.environ[key] = val

        # Write back to .env
        try:
            with open(p, "w", encoding="utf-8") as f:
                f.write("# ==============================================================================\n")
                f.write("# Alpaca Configuration & Online Provider Credentials\n")
                f.write("# ==============================================================================\n\n")
                for k, v in sorted(current_env.items()):
                    f.write(f"{k}={v}\n")
        except Exception as e:
            return {"success": False, "error": f"Failed to write .env file: {e}"}

        self.reload_credentials()
        return {"success": True, "configured": self.get_configured_providers()}

    def get_configured_providers(self) -> dict[str, bool]:
        """Returns map of providers and whether their API credentials are configured."""
        return {
            "alpaca": bool(self.alpaca_api_key),
            "openrouter": bool(self.openrouter_api_key),
            "huggingface": bool(self.huggingface_token),
            "cloudflare": bool(self.cloudflare_api_token and self.cloudflare_account_id),
            "opencode_zen": bool(self.opencode_zen_base_url),
            "opencode": _opencode_cli_available(),
            "groq": bool(self.groq_api_key),
            "orcarouter": bool(self.orcarouter_api_key),
            "gemini": bool(self.gemini_api_key),
            "cline_pass": bool(self.cline_api_key),
            "cline": _cline_cli_available(),
            **{name: _harness_configured(name) for name in AGENT_HARNESS_SPECS},
        }

    def get_masked_credentials(self) -> dict[str, Any]:
        """Returns masked credentials and configuration info for display in the UI."""

        def mask(s: str | None) -> str:
            if not s:
                return ""
            if len(s) <= 8:
                return "••••••••"
            return f"{s[:4]}••••{s[-4:]}"

        return {
            "alpaca": {
                "configured": bool(self.alpaca_api_key),
                "masked_key": mask(self.alpaca_api_key),
                "has_key": bool(self.alpaca_api_key),
                "auth_required": bool(self.alpaca_api_key),
            },
            "openrouter": {
                "configured": bool(self.openrouter_api_key),
                "masked_key": mask(self.openrouter_api_key),
                "has_key": bool(self.openrouter_api_key),
            },
            "huggingface": {
                "configured": bool(self.huggingface_token),
                "masked_key": mask(self.huggingface_token),
                "has_key": bool(self.huggingface_token),
            },
            "cloudflare": {
                "configured": bool(self.cloudflare_api_token and self.cloudflare_account_id),
                "masked_token": mask(self.cloudflare_api_token),
                "account_id": self.cloudflare_account_id,
                "has_token": bool(self.cloudflare_api_token),
            },
            "opencode_zen": {
                "configured": bool(self.opencode_zen_api_key or self.opencode_zen_base_url),
                "masked_key": mask(self.opencode_zen_api_key),
                "base_url": self.opencode_zen_base_url,
                "has_key": bool(self.opencode_zen_api_key),
            },
            "opencode": {
                "configured": _opencode_cli_available(),
                "masked_key": "",
                "has_key": False,
                "auth_required": False,
                "note": "Uses the local opencode CLI (free-tier models only work from within OpenCode).",
            },
            "groq": {
                "configured": bool(self.groq_api_key),
                "masked_key": mask(self.groq_api_key),
                "has_key": bool(self.groq_api_key),
            },
            "orcarouter": {
                "configured": bool(self.orcarouter_api_key),
                "masked_key": mask(self.orcarouter_api_key),
                "has_key": bool(self.orcarouter_api_key),
            },
            "gemini": {
                "configured": bool(self.gemini_api_key),
                "masked_key": mask(self.gemini_api_key),
                "has_key": bool(self.gemini_api_key),
            },
            "cline_pass": {
                "configured": bool(self.cline_api_key),
                "masked_key": mask(self.cline_api_key),
                "has_key": bool(self.cline_api_key),
            },
            "cline": {
                "configured": _cline_cli_available(),
                "masked_key": "",
                "has_key": False,
                "auth_required": False,
                "note": "Uses the local cline CLI as an agent harness (separate from the ClinePass API service).",
            },
            **{
                name: {
                    "configured": _harness_configured(name),
                    "masked_key": "",
                    "has_key": False,
                    "auth_required": False,
                    "note": (
                        f"Runs the {spec['binary']} agent CLI as a harness; "
                        f"set {spec['docker_image_env']} to run it in Docker."
                    ),
                }
                for name, spec in AGENT_HARNESS_SPECS.items()
            },
        }

    async def test_connection(self, provider: str, custom_keys: dict[str, str] | None = None) -> dict[str, Any]:
        """Verify API key validity against the remote provider API."""
        custom = custom_keys or {}
        try:
            if provider == "openrouter":
                api_key = custom.get("openrouter_api_key") or self.openrouter_api_key
                headers = {
                    "HTTP-Referer": "https://openclaw.ai",
                    "X-Title": "OpenClaw",
                    "X-OpenRouter-Categories": "cli-agent,personal-agent,programming-app",
                    "X-OpenRouter-App-Visibility": "hidden",
                }
                if api_key:
                    headers["Authorization"] = f"Bearer {api_key}"

                async with httpx.AsyncClient(timeout=15.0) as client:
                    resp = await client.get("https://openrouter.ai/api/v1/models", headers=headers)
                    if resp.status_code == 200:
                        data = resp.json()
                        count = len(data.get("data", []))
                        auth_status = (
                            "Authenticated with API Key." if api_key else "Public catalog verified (Free models ready)."
                        )
                        return {
                            "success": True,
                            "message": f"Connected to OpenRouter! {count} models available. {auth_status}",
                            "count": count,
                        }
                    return {
                        "success": False,
                        "error": self._format_http_error("OpenRouter", resp.status_code, resp.text[:200]),
                    }

            elif provider == "huggingface":
                api_key = custom.get("huggingface_token") or self.huggingface_token
                if not api_key:
                    return {"success": False, "error": "Hugging Face Token not provided."}

                headers = {"Authorization": f"Bearer {api_key}"}
                async with httpx.AsyncClient(timeout=15.0) as client:
                    resp = await client.get("https://huggingface.co/api/whoami-v2", headers=headers)
                    if resp.status_code == 200:
                        data = resp.json()
                        user = data.get("name", "authenticated")
                        return {"success": True, "message": f"Connected as user '{user}'."}
                    return {
                        "success": False,
                        "error": self._format_http_error("Hugging Face", resp.status_code, resp.text[:200]),
                    }

            elif provider == "cloudflare":
                api_token = custom.get("cloudflare_api_token") or self.cloudflare_api_token
                account_id = custom.get("cloudflare_account_id") or self.cloudflare_account_id
                if not api_token or not account_id:
                    return {"success": False, "error": "Cloudflare API Token and Account ID required."}

                headers = {"Authorization": f"Bearer {api_token}"}
                async with httpx.AsyncClient(timeout=15.0) as client:
                    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/models/search"
                    resp = await client.get(url, headers=headers)
                    if resp.status_code == 200:
                        data = resp.json()
                        count = len(data.get("result", []))
                        return {"success": True, "message": f"Connected to Cloudflare! {count} AI models found."}
                    return {
                        "success": False,
                        "error": self._format_http_error("Cloudflare", resp.status_code, resp.text[:200]),
                    }

            elif provider == "opencode":
                if not _opencode_cli_available():
                    return {
                        "success": False,
                        "error": "opencode CLI not found on PATH. Install OpenCode to use opencode: models.",
                    }
                try:
                    import subprocess

                    proc = subprocess.run(
                        ["opencode", "--version"],
                        capture_output=True,
                        text=True,
                        timeout=10,
                    )
                    if proc.returncode == 0:
                        return {
                            "success": True,
                            "message": f"opencode CLI available ({proc.stdout.strip() or 'ok'}).",
                        }
                    return {
                        "success": False,
                        "error": (proc.stderr or proc.stdout or "opencode CLI failed.").strip()[:300],
                    }
                except Exception as e:
                    return {"success": False, "error": f"opencode CLI error: {e}"}

            elif provider == "opencode_zen":
                api_key = custom.get("opencode_zen_api_key") or self.opencode_zen_api_key
                base_url = custom.get("opencode_zen_base_url") or self.opencode_zen_base_url
                if not base_url:
                    return {
                        "success": False,
                        "error": "OpenCode Zen base URL not configured. Set OPENCODE_ZEN_BASE_URL in Settings.",
                    }
                base_url = base_url.rstrip("/")
                headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
                async with httpx.AsyncClient(timeout=15.0) as client:
                    resp = await client.get(f"{base_url}/models", headers=headers)
                    if resp.status_code in (200, 201):
                        return {"success": True, "message": "Successfully reached endpoint!"}
                    if resp.status_code in (401, 403) and api_key:
                        pub_resp = await client.get(f"{base_url}/models")
                        if pub_resp.status_code in (200, 201):
                            pub_data = pub_resp.json()
                            pub_list = pub_data.get("data") or pub_data.get("models") or []
                            free_count = sum(
                                1
                                for m in pub_list
                                if isinstance(m, dict)
                                and ("-free" in str(m.get("id") or "").lower())
                                and self._is_usable_chat_model(str(m.get("id") or ""), model_type=m.get("type"))
                            )
                            return {
                                "success": False,
                                "error": (
                                    f"OpenCode Zen API key expired/rejected (HTTP {resp.status_code}). "
                                    f"Update or clear the key in Settings ({free_count} free Zen chat models "
                                    "are still available via OpenCode CLI)."
                                ),
                            }
                    return {"success": False, "error": self._format_http_error("Endpoint", resp.status_code, "")}

            elif provider == "groq":
                api_key = custom.get("groq_api_key") or self.groq_api_key
                if not api_key:
                    return {"success": False, "error": "Groq API Key not provided."}

                headers = {"Authorization": f"Bearer {api_key}"}
                async with httpx.AsyncClient(timeout=15.0) as client:
                    resp = await client.get("https://api.groq.com/openai/v1/models", headers=headers)
                    if resp.status_code == 200:
                        data = resp.json()
                        count = len(data.get("data", []))
                        return {"success": True, "message": f"Connected to Groq! {count} models available."}
                    return {
                        "success": False,
                        "error": self._format_http_error("Groq", resp.status_code, resp.text[:200]),
                    }

            elif provider == "orcarouter":
                api_key = custom.get("orcarouter_api_key") or self.orcarouter_api_key
                if not api_key:
                    return {"success": False, "error": "OrcaRouter API Key not provided."}

                headers = {"Authorization": f"Bearer {api_key}"}
                async with httpx.AsyncClient(timeout=15.0) as client:
                    resp = await client.get("https://api.orcarouter.ai/v1/models", headers=headers)
                    if resp.status_code == 200:
                        data = resp.json()
                        count = len(data.get("data", []))
                        return {"success": True, "message": f"Connected to OrcaRouter! {count} models available."}
                    return {
                        "success": False,
                        "error": self._format_http_error("OrcaRouter", resp.status_code, resp.text[:200]),
                    }

            elif provider == "gemini":
                api_key = custom.get("gemini_api_key") or self.gemini_api_key
                if not api_key:
                    return {"success": False, "error": "Gemini API Key not provided."}

                headers = {"x-goog-api-key": api_key}
                async with httpx.AsyncClient(timeout=15.0) as client:
                    resp = await client.get("https://generativelanguage.googleapis.com/v1beta/models", headers=headers)
                    if resp.status_code == 200:
                        data = resp.json()
                        count = len(data.get("models", []))
                        return {"success": True, "message": f"Connected to Gemini! {count} models available."}
                    return {
                        "success": False,
                        "error": self._format_http_error("Gemini", resp.status_code, resp.text[:200]),
                    }

            elif provider == "cline_pass":
                api_key = custom.get("cline_api_key") or self.cline_api_key
                if not api_key:
                    return {"success": False, "error": "Cline API Key not provided."}

                headers = {"Authorization": f"Bearer {api_key}"}
                async with httpx.AsyncClient(timeout=15.0) as client:
                    resp = await client.get("https://api.cline.bot/api/v1/models", headers=headers)
                    if resp.status_code == 200:
                        data = resp.json()
                        api_models = data.get("data", []) or data.get("models", [])
                        cp_models = [
                            m
                            for m in api_models
                            if isinstance(m, dict) and str(m.get("id") or m.get("name") or "").startswith("cline-pass/")
                        ]
                        if not cp_models:
                            cp_models = await self._fetch_cline_pass_subscription_models()
                        count = len(cp_models)
                        return {"success": True, "message": f"Connected to ClinePass! {count} models available."}
                    return {
                        "success": False,
                        "error": self._format_http_error("ClinePass", resp.status_code, resp.text[:200]),
                    }

            elif provider == "cline":
                if not _cline_cli_available():
                    return {"success": False, "error": "cline CLI not found on PATH. Install it or set CLINE_BIN."}
                import subprocess

                try:
                    cline_bin = os.getenv("CLINE_BIN") or "cline"
                    proc = subprocess.run(
                        [cline_bin, "--version"], capture_output=True, text=True, timeout=10, check=False
                    )
                    if proc.returncode == 0:
                        version = (proc.stdout or proc.stderr or "").strip().splitlines()
                        return {
                            "success": True,
                            "message": f"Connected to cline CLI{' ' + version[0] if version else ''}!",
                        }
                    return {
                        "success": False,
                        "error": (proc.stderr or proc.stdout or "cline CLI failed.").strip()[:300],
                    }
                except Exception as e:
                    return {"success": False, "error": f"cline CLI error: {e}"}

            elif provider in AGENT_HARNESS_SPECS:
                return await self._test_harness_connection(provider)

            return {"success": False, "error": f"Unknown provider '{provider}'"}

        except Exception as e:
            return {"success": False, "error": f"Connection test error: {e}"}

    async def _test_harness_connection(self, provider: str) -> dict[str, Any]:
        """Verify an agent-harness provider via its CLI `--version` or its Docker image."""
        import shutil
        import subprocess

        spec = AGENT_HARNESS_SPECS[provider]
        label = spec["label"]
        native_bin = os.getenv(spec["bin_env"]) or spec["binary"]
        if _harness_cli_available(provider):
            try:
                proc = subprocess.run(
                    [native_bin, "--version"], capture_output=True, text=True, timeout=10, check=False
                )
                if proc.returncode == 0:
                    version = (proc.stdout or proc.stderr or "").strip().splitlines()
                    return {
                        "success": True,
                        "message": f"Connected to {label} CLI{' ' + version[0] if version else ''}!",
                    }
                return {
                    "success": False,
                    "error": (proc.stderr or proc.stdout or f"{native_bin} --version failed.").strip()[:300],
                }
            except Exception as e:
                return {"success": False, "error": f"{label} CLI error: {e}"}
        docker_image = (os.getenv(spec["docker_image_env"]) or "").strip()
        if docker_image:
            if not shutil.which("docker"):
                return {
                    "success": False,
                    "error": f"{spec['docker_image_env']} is set but docker is not available on PATH.",
                }
            try:
                proc = subprocess.run(
                    ["docker", "image", "inspect", docker_image],
                    capture_output=True,
                    text=True,
                    timeout=15,
                    check=False,
                )
                if proc.returncode == 0:
                    return {"success": True, "message": f"Connected to {label} Docker image '{docker_image}'!"}
                return {
                    "success": False,
                    "error": (proc.stderr or proc.stdout or f"docker image inspect {docker_image} failed.").strip()[
                        :300
                    ],
                }
            except Exception as e:
                return {"success": False, "error": f"Docker inspect error: {e}"}
        return {
            "success": False,
            "error": (f"{label} CLI not found on PATH and {spec['docker_image_env']} is not set."),
        }

    _NON_CHAT_MODEL_RE = re.compile(
        r"(?:^|[/:_-])(?:"
        r"whisper|orpheus|tts|transcribe|transcription|"
        r"imagen|veo|lyria|nano-banana|gpt-image|imagine-image|imagine-video|stable-diffusion|flux|"
        r"embed|embedding|bge|voyage|"
        r"prompt-guard|llama-guard|safeguard|"
        r"robotics|computer-use|deep-research|aqa|realtime|gpt-live|native-audio|audio-preview|decision"
        r")(?:$|[/:_.-])"
        r"|(?:[-_]image(?:$|[-_:.])|[-_]lora$|\.gguf$|[-_]gguf$)",
        re.IGNORECASE,
    )

    @classmethod
    def _is_usable_chat_model(
        cls,
        model_id: str,
        *,
        architecture: dict[str, Any] | None = None,
        modalities: dict[str, Any] | None = None,
        model_type: str | None = None,
        active: Any = True,
        status: str | None = None,
    ) -> bool:
        """Return True only for active text/chat LLMs suitable for benchmark prompts."""
        mid = str(model_id or "").strip()
        if not mid:
            return False
        if active is False:
            return False
        if status and str(status).lower() in ("deprecated", "archived", "disabled", "retired"):
            return False
        if model_type and str(model_type).lower() not in ("chat", "text", "text-generation", "llm", "completion"):
            return False
        if isinstance(architecture, dict):
            out_mods = architecture.get("output_modalities")
            if isinstance(out_mods, list) and out_mods and "text" not in [str(x).lower() for x in out_mods]:
                return False
        if isinstance(modalities, dict):
            out_mods = modalities.get("output")
            if isinstance(out_mods, list) and out_mods and "text" not in [str(x).lower() for x in out_mods]:
                return False
        return not cls._NON_CHAT_MODEL_RE.search(mid)

    async def _fetch_cline_pass_subscription_models(self) -> list[dict[str, Any]]:
        """Fetch live ClinePass subscription models (cline-pass/*) from models.dev,
        falling back to the local opencode CLI catalog if models.dev is unreachable.
        """
        sub_models: list[dict[str, Any]] = []
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.get("https://models.dev/api.json")
                if resp.status_code == 200:
                    payload = resp.json()
                    cp_block = payload.get("cline-pass") if isinstance(payload, dict) else None
                    cp_models = cp_block.get("models") if isinstance(cp_block, dict) else None
                    if isinstance(cp_models, dict):
                        for m_id, info in cp_models.items():
                            if not isinstance(info, dict):
                                continue
                            if not self._is_usable_chat_model(
                                m_id,
                                modalities=info.get("modalities"),
                                status=info.get("status"),
                            ):
                                continue
                            slug = m_id if m_id.startswith("cline-pass/") else f"cline-pass/{m_id}"
                            raw_limit = info.get("limit")
                            limit: dict[str, Any] = raw_limit if isinstance(raw_limit, dict) else {}
                            sub_models.append(
                                {
                                    "id": slug,
                                    "name": info.get("name") or slug,
                                    "label": info.get("name") or slug,
                                    "context_length": int(limit.get("context") or 131072),
                                    "reasoning": bool(info.get("reasoning")),
                                }
                            )
        except Exception as e:
            logger.debug(f"Could not fetch ClinePass catalog from models.dev: {e}")

        if not sub_models and _opencode_cli_available():
            try:
                import subprocess

                proc = subprocess.run(["opencode", "models"], capture_output=True, text=True, timeout=15)
                if proc.returncode == 0:
                    for raw_line in proc.stdout.splitlines():
                        line = raw_line.strip()
                        if not line.startswith("cline-pass/"):
                            continue
                        slug = line[len("cline-pass/") :] if line.startswith("cline-pass/cline-pass/") else line
                        if self._is_usable_chat_model(slug):
                            sub_models.append({"id": slug, "name": slug, "label": slug, "context_length": 131072})
            except Exception as e:
                logger.debug(f"Could not read ClinePass models from opencode CLI: {e}")

        return sub_models

    async def fetch_live_models(
        self, provider: str = "all", query: str = "", free_only: bool = False
    ) -> list[dict[str, Any]]:
        """Dynamically fetch and search available models from remote provider APIs in real-time."""
        results: list[dict[str, Any]] = []
        providers_to_query = (
            [
                "openrouter",
                "huggingface",
                "cloudflare",
                "opencode_zen",
                "opencode",
                "groq",
                "orcarouter",
                "gemini",
                "cline_pass",
                "cline",
                *AGENT_HARNESS_SPECS,
            ]
            if provider == "all"
            else [provider]
        )

        query_lower = query.lower().strip()

        # 1. OpenRouter Live Discovery
        if "openrouter" in providers_to_query:
            try:
                headers = {}
                if self.openrouter_api_key:
                    headers["Authorization"] = f"Bearer {self.openrouter_api_key}"
                async with httpx.AsyncClient(timeout=10.0) as client:
                    resp = await client.get("https://openrouter.ai/api/v1/models", headers=headers)
                    if resp.status_code == 200:
                        data = resp.json()
                        raw_models = data.get("data", [])
                        self._cached_live_models["openrouter"] = raw_models
                        for m in raw_models:
                            m_id = m.get("id", "")
                            if not self._is_usable_chat_model(m_id, architecture=m.get("architecture")):
                                continue
                            m_name = m.get("name", m_id)
                            desc = m.get("description", "")
                            ctx = m.get("context_length", 0)
                            pricing = m.get("pricing", {})
                            prompt_p = float(pricing.get("prompt", 0) or 0)
                            comp_p = float(pricing.get("completion", 0) or 0)
                            is_free = (prompt_p == 0 and comp_p == 0) or m_id.endswith(":free")

                            if free_only and not is_free:
                                continue
                            if query_lower and (query_lower not in m_id.lower() and query_lower not in m_name.lower()):
                                continue

                            pricing_str = (
                                "Free (Rate-limited)"
                                if is_free
                                else (
                                    f"${prompt_p * 1e6:.2f}/M in, ${comp_p * 1e6:.2f}/M out"
                                    if (prompt_p > 0 or comp_p > 0)
                                    else "Paid Tier"
                                )
                            )

                            results.append(
                                {
                                    "id": f"openrouter:{m_id}",
                                    "name": m_id,
                                    "label": m_name,
                                    "provider": "openrouter",
                                    "free": is_free,
                                    "free_tier": "Free (Rate-limited)" if is_free else "Paid Tier",
                                    "pricing_label": pricing_str,
                                    "context_length": ctx,
                                    "description": desc[:200] + "..." if len(desc) > 200 else desc,
                                    "pricing": pricing,
                                    # OpenRouter publishes per-model reasoning capability.
                                    "reasoning": bool(m.get("reasoning")),
                                }
                            )
            except Exception as e:
                logger.warning(f"Error discovering OpenRouter models: {e}")

        # 2. Hugging Face Live Discovery (query Inference Providers router so every
        # listed model actually has a live serverless chat provider instead of raw GGUFs)
        if "huggingface" in providers_to_query:
            try:
                headers = {}
                if self.huggingface_token:
                    headers["Authorization"] = f"Bearer {self.huggingface_token}"
                router_models_url = os.getenv("HUGGINGFACE_ROUTER_MODELS_URL", "https://router.huggingface.co/v1/models")
                async with httpx.AsyncClient(timeout=12.0) as client:
                    resp = await client.get(router_models_url, headers=headers)
                    if resp.status_code == 200:
                        payload = resp.json()
                        hf_models = payload.get("data", []) if isinstance(payload, dict) else payload
                        if isinstance(hf_models, list):
                            self._cached_live_models["huggingface"] = hf_models
                            for m in hf_models:
                                if not isinstance(m, dict):
                                    continue
                                m_id = m.get("id", "")
                                if not self._is_usable_chat_model(m_id, architecture=m.get("architecture")):
                                    continue
                                prov_entries = m.get("providers") or []
                                live_provs = [
                                    p for p in prov_entries if isinstance(p, dict) and p.get("status") == "live"
                                ]
                                if prov_entries and not live_provs:
                                    continue
                                if query_lower and query_lower not in m_id.lower():
                                    continue
                                ctx_vals = [
                                    int(p.get("context_length") or 0)
                                    for p in (live_provs or prov_entries)
                                    if isinstance(p, dict)
                                ]
                                ctx_len = max(ctx_vals) if ctx_vals and max(ctx_vals) > 0 else 32768
                                prov_names = [str(p.get("provider")) for p in live_provs[:3] if p.get("provider")]
                                prov_summary = f" via {', '.join(prov_names)}" if prov_names else ""
                                results.append(
                                    {
                                        "id": f"huggingface:{m_id}",
                                        "name": m_id,
                                        "label": m_id.split("/")[-1],
                                        "provider": "huggingface",
                                        "free": True,
                                        "free_tier": "HF Router Credits",
                                        "pricing_label": "HF Inference Credits / PRO",
                                        "context_length": ctx_len,
                                        "description": f"Live Hugging Face Router chat model ({m_id}{prov_summary}).",
                                    }
                                )
            except Exception as e:
                logger.warning(f"Error discovering Hugging Face models: {e}")

        # 3. OpenCode Zen Live Discovery (All models + free tiers; falls back to public
        # unauthenticated free catalog if a stored paid API key has expired)
        if "opencode_zen" in providers_to_query:
            base_url = (self.opencode_zen_base_url or "").strip().rstrip("/")
            if not base_url:
                if provider == "opencode_zen":
                    raise ValueError("OpenCode Zen base URL not configured. Set OPENCODE_ZEN_BASE_URL in Settings.")
            else:
                try:
                    headers = {}
                    if self.opencode_zen_api_key:
                        headers["Authorization"] = f"Bearer {self.opencode_zen_api_key}"

                    key_rejected = False
                    async with httpx.AsyncClient(timeout=10.0) as client:
                        resp = await client.get(f"{base_url}/models", headers=headers)
                        if resp.status_code in (401, 403) and headers:
                            key_rejected = True
                            resp = await client.get(f"{base_url}/models")
                        if resp.status_code == 200:
                            data = resp.json()
                            raw_list = data.get("data") or data.get("models") or []
                            if isinstance(raw_list, list) and raw_list:
                                for m in raw_list:
                                    m_id = str((m.get("id") or m.get("name") or "") if isinstance(m, dict) else m)
                                    m_type = m.get("type") if isinstance(m, dict) else None
                                    if not m_id:
                                        continue
                                    if not self._is_usable_chat_model(m_id, model_type=m_type):
                                        continue
                                    label = m.get("label") or m.get("name") or m_id if isinstance(m, dict) else m_id
                                    is_free = "-free" in m_id.lower() or ":free" in m_id.lower()

                                    if (free_only or key_rejected) and not is_free:
                                        continue

                                    # Free-tier Zen models reject raw HTTP (403 from
                                    # outside OpenCode), so advertise them under the
                                    # opencode: prefix which always shells out to the CLI.
                                    # The CLI needs the opencode/ namespace on -m.
                                    zen_id = f"opencode:opencode/{m_id}" if is_free else f"opencode_zen:{m_id}"
                                    if query_lower and (
                                        query_lower not in zen_id.lower() and query_lower not in label.lower()
                                    ):
                                        continue

                                    free_tier_str = "Free (Zen No-Key)" if is_free else "Zen Quota / Key"
                                    pricing_str = "Free Tier" if is_free else "Paid / BYOK"

                                    results.append(
                                        {
                                            "id": zen_id,
                                            "name": m_id,
                                            "label": f"OpenCode Zen {label}",
                                            "provider": "opencode" if is_free else "opencode_zen",
                                            "free": is_free,
                                            "free_tier": free_tier_str,
                                            "pricing_label": pricing_str,
                                            "context_length": 65536,
                                            "description": f"Model {m_id} hosted on OpenCode Zen.",
                                        }
                                    )
                except Exception as e:
                    logger.warning(f"Error discovering OpenCode Zen models: {e}")

        # 3b. OpenCode CLI Live Discovery (models the local opencode binary can run;
        # free-tier Zen models only answer when launched from within OpenCode).
        if "opencode" in providers_to_query:
            try:
                if not _opencode_cli_available():
                    if provider == "opencode":
                        raise ValueError("opencode CLI not found on PATH. Install OpenCode to browse opencode: models.")
                else:
                    import subprocess

                    proc = subprocess.run(
                        ["opencode", "models"],
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )
                    if proc.returncode != 0:
                        raise RuntimeError((proc.stderr or proc.stdout or "opencode models failed").strip()[:300])
                    oc_items: list[dict[str, Any]] = []
                    for line in proc.stdout.splitlines():
                        m_id = line.strip()
                        if not m_id or m_id.startswith("#"):
                            continue
                        # Skip gateways requiring separate gateway IDs and double-prefixed ClinePass slugs
                        if m_id.startswith("cloudflare-ai-gateway/") or m_id.startswith("cline-pass/cline-pass/"):
                            continue
                        if not self._is_usable_chat_model(m_id):
                            continue
                        is_free = "-free" in m_id.lower() or ":free" in m_id.lower()
                        if free_only and not is_free:
                            continue
                        oc_id = f"opencode:{m_id}"
                        if query_lower and (
                            query_lower not in oc_id.lower() and query_lower not in m_id.lower()
                        ):
                            continue
                        oc_items.append(
                            {
                                "id": oc_id,
                                "name": m_id,
                                "label": f"OpenCode {m_id}",
                                "provider": "opencode",
                                "free": is_free,
                                "free_tier": "Free (OpenCode CLI)" if is_free else "OpenCode catalog",
                                "pricing_label": "Free (via CLI)" if is_free else "OpenCode catalog",
                                "context_length": 131072,
                                "reasoning": "thinking" in m_id.lower() or "reason" in m_id.lower(),
                                "description": (
                                    f"Model {m_id} via the local opencode CLI. "
                                    "Benchmarks shell out to `opencode run` so free-tier models work."
                                ),
                            }
                        )
                    oc_items.sort(key=lambda x: (not (x["free"] and x["name"].startswith("opencode/")), not x["free"], x["name"]))
                    results.extend(oc_items)
            except Exception as e:
                logger.warning(f"Error discovering OpenCode CLI models: {e}")

        # 4. Cloudflare Workers AI Live Discovery (10k Neurons/day free tier)
        if "cloudflare" in providers_to_query:
            try:
                cf_models: list[dict[str, Any]] = []
                # Try account search first if credentials configured
                if self.cloudflare_account_id and self.cloudflare_api_token:
                    headers = {"Authorization": f"Bearer {self.cloudflare_api_token}"}
                    cf_url = f"https://api.cloudflare.com/client/v4/accounts/{self.cloudflare_account_id}/ai/models/search?task=Text%20Generation"
                    if query_lower:
                        cf_url += f"&search={query_lower}"
                    async with httpx.AsyncClient(timeout=10.0) as client:
                        resp = await client.get(cf_url, headers=headers)
                        if resp.status_code == 200:
                            cf_models = resp.json().get("result", [])

                # If no models found from account endpoint or credentials not set, discover live catalog
                if not cf_models:
                    async with httpx.AsyncClient(timeout=10.0, headers={"User-Agent": "Alpaca-LLM-Suite"}) as client:
                        resp = await client.get(
                            "https://api.github.com/repos/cloudflare/cloudflare-docs/contents/src/content/workers-ai-models"
                        )
                        if resp.status_code == 200:
                            entries = resp.json()
                            if isinstance(entries, list):
                                for item in entries:
                                    fname = item.get("name", "")
                                    if fname.endswith(".json"):
                                        m_name = f"@cf/{fname[:-5]}"
                                        cf_models.append(
                                            {"name": m_name, "description": f"Cloudflare Workers AI model ({m_name})."}
                                        )

                for m in cf_models:
                    m_name = m.get("name", "")
                    if not self._is_usable_chat_model(m_name):
                        continue
                    if query_lower and query_lower not in m_name.lower():
                        continue
                    props = {
                        p.get("property_id"): p.get("value")
                        for p in (m.get("properties") or [])
                        if isinstance(p, dict)
                    }
                    requires_paid = str(props.get("require_workers_paid", "")).lower() == "true"
                    is_free = not requires_paid
                    if free_only and not is_free:
                        continue
                    try:
                        ctx_len = int(props.get("context_window") or 128000)
                    except (TypeError, ValueError):
                        ctx_len = 128000
                    is_reasoning = str(props.get("reasoning", "")).lower() == "true"

                    results.append(
                        {
                            "id": f"cloudflare:{m_name}",
                            "name": m_name,
                            "label": m_name.split("/")[-1],
                            "provider": "cloudflare",
                            "free": is_free,
                            "free_tier": "10k Neurons/day Free" if is_free else "Workers Paid Required",
                            "pricing_label": "10k Neurons/day Free" if is_free else "Workers Paid Tier",
                            "context_length": ctx_len,
                            "reasoning": is_reasoning,
                            "description": m.get(
                                "description", f"Cloudflare Workers AI model ({m_name}). 10k Neurons/day free tier."
                            ),
                        }
                    )
            except Exception as e:
                logger.warning(f"Error discovering Cloudflare models: {e}")

        # 5. Groq Live Discovery (Free tier: open models, no published rate limits)
        if "groq" in providers_to_query:
            try:
                headers = {}
                if self.groq_api_key:
                    headers["Authorization"] = f"Bearer {self.groq_api_key}"
                async with httpx.AsyncClient(timeout=10.0) as client:
                    resp = await client.get("https://api.groq.com/openai/v1/models", headers=headers)
                    if resp.status_code == 200:
                        data = resp.json()
                        raw_models = data.get("data", []) if isinstance(data, dict) else []
                        self._cached_live_models["groq"] = raw_models
                        for m in raw_models:
                            m_id = m.get("id", "") if isinstance(m, dict) else ""
                            if not self._is_usable_chat_model(m_id, active=m.get("active", True)):
                                continue
                            owned = m.get("owned_by", "") if isinstance(m, dict) else ""
                            if query_lower and query_lower not in m_id.lower():
                                continue

                            results.append(
                                {
                                    "id": f"groq:{m_id}",
                                    "name": m_id,
                                    "label": m_id,
                                    "provider": "groq",
                                    "free": True,
                                    "free_tier": "Free (Groq)",
                                    "pricing_label": "Free (Rate-limited)",
                                    "context_length": m.get("context_window") or m.get("context_length") or 131072,
                                    "reasoning": "reasoning" in (m.get("supported_features") or []),
                                    "description": f"Groq hosted model {m_id} ({owned}).",
                                }
                            )
            except Exception as e:
                logger.warning(f"Error discovering Groq models: {e}")

        # 6. OrcaRouter Live Discovery (OpenAI-compatible gateway, keyed catalog)
        if "orcarouter" in providers_to_query:
            try:
                headers = {}
                if self.orcarouter_api_key:
                    headers["Authorization"] = f"Bearer {self.orcarouter_api_key}"
                async with httpx.AsyncClient(timeout=10.0) as client:
                    resp = await client.get("https://api.orcarouter.ai/v1/models", headers=headers)
                    if resp.status_code == 200:
                        data = resp.json()
                        raw_models = data.get("data", []) if isinstance(data, dict) else []
                        self._cached_live_models["orcarouter"] = raw_models
                        for m in raw_models:
                            m_id = m.get("id", "") if isinstance(m, dict) else ""
                            if not self._is_usable_chat_model(m_id):
                                continue
                            owned = m.get("owned_by", "") if isinstance(m, dict) else ""
                            if query_lower and query_lower not in m_id.lower():
                                continue

                            results.append(
                                {
                                    "id": f"orcarouter:{m_id}",
                                    "name": m_id,
                                    "label": m_id,
                                    "provider": "orcarouter",
                                    "free": m_id.endswith(":free") or "/free" in m_id,
                                    "free_tier": "OrcaRouter catalog",
                                    "pricing_label": "Provider price (no markup)",
                                    "context_length": m.get("context_window") or m.get("context_length") or 131072,
                                    "reasoning": False,
                                    "description": f"OrcaRouter gateway model {m_id} ({owned}).".strip(),
                                }
                            )
            except Exception as e:
                logger.warning(f"Error discovering OrcaRouter models: {e}")

        # 7. Gemini Live Discovery (Google AI Studio, free tier: rate-limited, no card)
        if "gemini" in providers_to_query:
            try:
                headers = {}
                if self.gemini_api_key:
                    headers["x-goog-api-key"] = self.gemini_api_key
                async with httpx.AsyncClient(timeout=10.0) as client:
                    resp = await client.get("https://generativelanguage.googleapis.com/v1beta/models", headers=headers)
                    if resp.status_code == 200:
                        data = resp.json()
                        raw_models = data.get("models", []) if isinstance(data, dict) else []
                        self._cached_live_models["gemini"] = raw_models
                        for m in raw_models:
                            m_name = m.get("name", "") if isinstance(m, dict) else ""
                            m_id = m_name.split("/")[-1] if m_name.startswith("models/") else m_name
                            if not self._is_usable_chat_model(m_id):
                                continue
                            display = m.get("displayName", m_id) if isinstance(m, dict) else m_id
                            methods = m.get("supportedGenerationMethods", []) if isinstance(m, dict) else []
                            if "generateContent" not in methods:
                                continue
                            if query_lower and query_lower not in m_id.lower() and query_lower not in display.lower():
                                continue

                            results.append(
                                {
                                    "id": f"gemini:{m_id}",
                                    "name": display,
                                    "label": display,
                                    "provider": "gemini",
                                    "free": True,
                                    "free_tier": "Free (Google AI Studio)",
                                    "pricing_label": "Free (Rate-limited)",
                                    "context_length": m.get("inputTokenLimit", 1048576)
                                    if isinstance(m, dict)
                                    else 1048576,
                                    "reasoning": bool(m.get("thinking")) if isinstance(m, dict) else False,
                                    "description": f"Google Gemini model {m_id} ({display}).",
                                }
                            )
            except Exception as e:
                logger.warning(f"Error discovering Gemini models: {e}")

        if "cline_pass" in providers_to_query:
            if not self.cline_api_key:
                if provider == "cline_pass":
                    raise ValueError("Cline API Key not configured. Set CLINE_API_KEY in Settings.")
            else:
                try:
                    headers = {"Authorization": f"Bearer {self.cline_api_key}"}
                    api_sub_models: list[dict[str, Any]] = []
                    async with httpx.AsyncClient(timeout=10.0) as client:
                        resp = await client.get("https://api.cline.bot/api/v1/models", headers=headers)
                        if resp.status_code == 200:
                            data = resp.json()
                            api_models = data.get("data") or data.get("models") or []
                            if isinstance(api_models, list) and api_models and isinstance(api_models[0], str):
                                api_models = [{"id": m} for m in api_models]
                            if isinstance(api_models, list):
                                api_sub_models = [
                                    m
                                    for m in api_models
                                    if isinstance(m, dict)
                                    and str(m.get("id") or m.get("name") or "").startswith("cline-pass/")
                                ]

                    # ClinePass only exposes cline-pass/* subscription models; Cline pay-as-you-go
                    # API models live under a separate billing pool and return HTTP 402 without credits.
                    sub_models = api_sub_models or await self._fetch_cline_pass_subscription_models()

                    seen_cp: set[str] = set()
                    cline_pass_only: list[dict[str, Any]] = []
                    for m in sub_models:
                        m_id = str(m.get("id") or m.get("name") or "").strip()
                        if not m_id or not m_id.startswith("cline-pass/") or m_id in seen_cp:
                            continue
                        if not self._is_usable_chat_model(m_id):
                            continue
                        seen_cp.add(m_id)
                        cline_pass_only.append(m)

                    self._cached_live_models["cline_pass"] = cline_pass_only
                    for m in cline_pass_only:
                        m_id = str(m.get("id") or m.get("name") or "").strip()
                        label = m.get("label") or m.get("name") or m_id
                        if query_lower and query_lower not in m_id.lower() and query_lower not in str(label).lower():
                            continue
                        results.append(
                            {
                                "id": f"cline_pass:{m_id}",
                                "name": m_id,
                                "label": label,
                                "provider": "cline_pass",
                                "free": True,
                                "free_tier": "ClinePass Subscription",
                                "pricing_label": "Included in ClinePass",
                                "context_length": m.get("context_window") or m.get("context_length") or 131072,
                                "reasoning": bool(
                                    m.get("reasoning")
                                    or m.get("supports_reasoning")
                                    or "reasoning" in (m.get("capabilities") or [])
                                ),
                                "description": f"ClinePass subscription model {m_id}.",
                            }
                        )
                except Exception as e:
                    logger.warning(f"Error discovering ClinePass models: {e}")

        if "cline" in providers_to_query:
            if not _cline_cli_available():
                if provider == "cline":
                    raise ValueError("cline CLI not found on PATH. Install it or set CLINE_BIN.")
            else:
                raw_models = self._cached_live_models.get("cline_pass")
                if raw_models is None and self.cline_api_key:
                    try:
                        headers = {"Authorization": f"Bearer {self.cline_api_key}"}
                        api_sub_models = []
                        async with httpx.AsyncClient(timeout=10.0) as client:
                            resp = await client.get("https://api.cline.bot/api/v1/models", headers=headers)
                            if resp.status_code == 200:
                                data = resp.json()
                                api_models = data.get("data") or data.get("models") or []
                                if isinstance(api_models, list) and api_models and isinstance(api_models[0], str):
                                    api_models = [{"id": m} for m in api_models]
                                if isinstance(api_models, list):
                                    api_sub_models = [
                                        m
                                        for m in api_models
                                        if isinstance(m, dict)
                                        and str(m.get("id") or m.get("name") or "").startswith("cline-pass/")
                                    ]
                        raw_models = api_sub_models or await self._fetch_cline_pass_subscription_models()
                        self._cached_live_models["cline_pass"] = raw_models
                    except Exception as e:
                        logger.warning(f"Error discovering Cline harness models: {e}")

                if not query_lower or query_lower in "cline:default":
                    results.append(
                        {
                            "id": "cline:default",
                            "name": "default",
                            "label": "Cline harness (configured default)",
                            "provider": "cline",
                            "free": False,
                            "free_tier": "Local CLI",
                            "pricing_label": "Uses the CLI's configured provider",
                            "context_length": 0,
                            "reasoning": False,
                            "description": "Runs the prompt through the local cline CLI agent harness.",
                        }
                    )

                for m in raw_models or []:
                    if not isinstance(m, dict):
                        continue
                    m_id = m.get("id") or m.get("name") or ""
                    if not m_id:
                        continue
                    label = m.get("label") or m.get("name") or m_id
                    slug = m_id if m_id.startswith("cline-pass/") else f"cline-pass/{m_id}"
                    display = f"Cline harness - {label}"
                    if query_lower and query_lower not in slug.lower() and query_lower not in display.lower():
                        continue
                    results.append(
                        {
                            "id": f"cline:{slug}",
                            "name": slug,
                            "label": display,
                            "provider": "cline",
                            "free": False,
                            "free_tier": "Local CLI",
                            "pricing_label": "Cline harness via local CLI",
                            "context_length": m.get("context_window") or m.get("context_length") or 131072,
                            "reasoning": bool(
                                m.get("reasoning")
                                or m.get("supports_reasoning")
                                or "reasoning" in (m.get("capabilities") or [])
                            ),
                            "description": f"Runs {slug} through the cline CLI agent harness.",
                        }
                    )

        for harness_name in [name for name in providers_to_query if name in AGENT_HARNESS_SPECS]:
            spec = AGENT_HARNESS_SPECS[harness_name]
            if not _harness_configured(harness_name):
                if provider == harness_name:
                    raise ValueError(
                        f"{spec['label']} not available. Install the {spec['binary']} CLI "
                        f"or set {spec['docker_image_env']}."
                    )
                continue
            default_bits = f"{harness_name}:default"
            if not query_lower or query_lower in default_bits:
                results.append(
                    {
                        "id": default_bits,
                        "name": "default",
                        "label": f"{spec['label']} (configured default)",
                        "provider": harness_name,
                        "free": False,
                        "free_tier": "Local CLI",
                        "pricing_label": f"Uses the {spec['binary']} agent CLI",
                        "context_length": 0,
                        "reasoning": False,
                        "description": f"Runs the prompt through the local {spec['binary']} agent harness.",
                    }
                )
            for m_id in (os.getenv(spec["models_env"]) or "").split(","):
                m_id = m_id.strip()
                if not m_id:
                    continue
                model_id = f"{harness_name}:{m_id}"
                if query_lower and query_lower not in model_id.lower():
                    continue
                results.append(
                    {
                        "id": model_id,
                        "name": m_id,
                        "label": f"{spec['label']} - {m_id}",
                        "provider": harness_name,
                        "free": False,
                        "free_tier": "Local CLI",
                        "pricing_label": f"{spec['binary']} agent harness",
                        "context_length": 0,
                        "reasoning": False,
                        "description": f"Runs {m_id} through the {spec['binary']} agent harness.",
                    }
                )

        return results

    def get_selected_models(self) -> list[dict[str, Any]]:
        """Returns the user-selected online models list (persisted to disk).

        If the file exists, return the exact stored list (even if empty []).
        If the file does not exist, return [] so unselected models never show up automatically.
        """
        if self._selected_models_file.exists():
            try:
                with open(self._selected_models_file, encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        return data
            except Exception:
                pass
        return []

    def save_selected_models(self, models: list[dict[str, Any]]) -> dict[str, Any]:
        """Save user's custom selection of online models to disk."""
        try:
            self._selected_models_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self._selected_models_file, "w", encoding="utf-8") as f:
                json.dump(models, f, indent=2)
            return {"success": True, "count": len(models)}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def get_available_models(self) -> list[dict[str, Any]]:
        """Returns all models from active selection with configured status."""
        configured = self.get_configured_providers()
        models = self.get_selected_models()
        enriched = []
        for m in models:
            item = dict(m)
            prov = item.get("provider", "openrouter")
            item["configured"] = configured.get(prov, False)
            enriched.append(item)
        return enriched

    @staticmethod
    def is_online_model(model_identifier: str) -> bool:
        """Determines if a model string corresponds to an online provider."""
        prefixes = (
            "openrouter:",
            "huggingface:",
            "cloudflare:",
            "opencode_zen:",
            "opencode:",
            "hf:",
            "groq:",
            "orcarouter:",
            "gemini:",
            "cline_pass:",
            "cline:",
            "cline-pass:",
            *(f"{name}:" for name in AGENT_HARNESS_SPECS),
            *(f"{alias}:" for alias in _HARNESS_ALIASES),
        )
        return any(model_identifier.startswith(p) for p in prefixes)

    @staticmethod
    def parse_model_identifier(model_identifier: str) -> tuple[str, str]:
        """Splits model identifier into (provider, raw_model_name)."""
        valid_providers = {
            "openrouter",
            "huggingface",
            "hf",
            "cloudflare",
            "opencode_zen",
            "opencode",
            "groq",
            "orcarouter",
            "gemini",
            "cline_pass",
            "cline",
            "cline-pass",
            "clinepass",
            *AGENT_HARNESS_SPECS,
            *_HARNESS_ALIASES,
        }
        if ":" in model_identifier:
            provider, raw_model = model_identifier.split(":", 1)
            provider_clean = provider.lower()
            if provider_clean in valid_providers:
                if provider_clean == "hf":
                    provider_clean = "huggingface"
                if provider_clean in ("cline-pass", "clinepass"):
                    provider_clean = "cline_pass"
                if provider_clean in _HARNESS_ALIASES:
                    provider_clean = _HARNESS_ALIASES[provider_clean]
                return provider_clean, raw_model
        return "local", model_identifier

    @staticmethod
    def _decode_json_response(resp, provider_label: str) -> tuple[dict | None, dict | None]:
        """Parse a JSON response body, returning (data, None) on success.

        Also transparently handles Server-Sent-Events (streaming) responses: if the
        endpoint streams deltas (and `stream: false` was ignored), the deltas are
        accumulated into a single OpenAI-style `choices[0].message.content` so the
        rest of the pipeline works unchanged.

        If the endpoint returns HTTP 200 with a non-JSON body (e.g. a
        misconfigured base URL answering 'Not Found'), returns (None, error_dict)
        so callers surface a clear error instead of a cryptic JSONDecodeError.
        """
        import json as _json

        headers = getattr(resp, "headers", None)
        content_type = ""
        if headers is not None and hasattr(headers, "get"):
            ct = headers.get("content-type", "")
            if isinstance(ct, str):
                content_type = ct
        text = getattr(resp, "text", "") or ""

        if "text/event-stream" in content_type.lower() or (
            isinstance(text, str) and text.lstrip().startswith("data:")
        ):
            parts: list[str] = []
            finish_reason = None
            for raw in text.splitlines():
                raw = raw.strip()
                if not raw or not raw.startswith("data:"):
                    continue
                payload = raw[len("data:") :].strip()
                if payload in ("", "[DONE]"):
                    continue
                try:
                    evt = _json.loads(payload)
                except Exception:
                    continue
                if evt.get("error") is not None:
                    return evt, None
                for ch in (evt.get("choices") or [])[:1]:
                    delta = ch.get("delta", {}) or {}
                    if delta.get("content"):
                        parts.append(delta["content"])
                    if ch.get("finish_reason"):
                        finish_reason = ch.get("finish_reason")
            return {"choices": [{"message": {"content": "".join(parts)}, "finish_reason": finish_reason}]}, None
        try:
            data = resp.json()
        except Exception as exc:
            latency = 0.0
            with suppress(RuntimeError):
                latency = resp.elapsed.total_seconds() if resp.elapsed else 0.0
            return None, {
                "success": False,
                "latency": latency,
                "response": None,
                "tokens_generated": 0,
                "error": (
                    f"{provider_label} returned HTTP {resp.status_code} with a non-JSON body ({exc}): "
                    f"{resp.text[:200]!r}. Verify the provider base URL and credentials."
                ),
            }
        # Some gateways (e.g. ClinePass) nest the completion one level deep as
        # {"data": {"choices": [...]}} instead of the flat OpenAI shape. Unwrap it
        # so the rest of the pipeline parses the completion normally.
        if isinstance(data, dict) and "choices" not in data:
            inner = data.get("data")
            if isinstance(inner, dict) and "choices" in inner:
                data = inner
        return data, None

    def _extract_online_content(
        self, data: dict, provider_label: str
    ) -> tuple[str | None, str | None, str | None, str | None]:
        """Pull completion text out of an OpenAI-style response.

        Returns (content, thinking, finish_reason, None) on success, or
        (None, thinking, finish_reason, error_message) when the body has no choices or
        an empty/None message (content filter, length limit, or a tool-call response)
        so callers do NOT silently report success with no text. The final ``content``
        has any inline ``<think>...</think>`` blocks removed so it is pure output
        (code), while ``thinking`` preserves the model's reasoning (from OpenRouter's
        ``reasoning`` field or inline blocks) for optional display.
        """
        import json as _json

        embedded_error = data.get("error")
        if embedded_error is not None:
            if isinstance(embedded_error, dict):
                metadata = embedded_error.get("metadata") or {}
                error_type = metadata.get("error_type") if isinstance(metadata, dict) else None
                detail = (
                    f"code={embedded_error.get('code')}, status={embedded_error.get('status')}, "
                    f"error_type={error_type or embedded_error.get('error_type')}: "
                    f"{embedded_error.get('message') or 'Unknown provider error'}"
                )
            else:
                detail = str(embedded_error)
            return None, None, None, f"{provider_label} returned HTTP 200 with embedded provider error ({detail})"
        choices = data.get("choices") or []
        if not choices:
            return (
                None,
                None,
                None,
                (
                    f"{provider_label} returned HTTP 200 with no choices (possible content filter or "
                    f"max-token limit). Body: {str(data)[:200]}"
                ),
            )
        choice = choices[0] if isinstance(choices[0], dict) else {}
        msg = choice.get("message", {}) or {}
        raw = msg.get("content") or ""
        tag_re = r"<think[^>]*>[\s\S]*?</think[^>]*>"
        inline_think = re.findall(tag_re, raw, flags=re.I)
        clean = re.sub(tag_re + r"\s*", "", raw, flags=re.I)
        reasoning = msg.get("reasoning") or msg.get("reasoning_content")
        thinking = reasoning or "\n".join(inline_think) or None
        finish = choice.get("finish_reason")
        if clean.strip():
            return clean, thinking, finish, None
        tool_calls = msg.get("tool_calls")
        if tool_calls:
            return _json.dumps(tool_calls), thinking, finish, None
        return None, thinking, finish, f"{provider_label} returned an empty response (finish_reason={finish})."

    # Reasoning-model name hints. These models spend a meaningful chunk of their
    # output budget on a ` thinking` block or a `reasoning` field before writing
    # the actual answer, so plain `max_tokens` reservations starve the response.
    _THINKING_MODEL_HINTS = (
        "deepseek",
        "qwen3",
        "qwen2.5",
        "r1",
        "thinking",
        "reasoning",
        "reasoner",
        "gpt-oss",
        "gemini-2.5",
        "gemini-3",
        "glm",
        "kimi",
        "qwq",
        "grok",
    )

    @classmethod
    def _is_thinking_model_name(cls, model_name: str) -> bool:
        """Name-hint fallback: detect a reasoning model when the provider exposes no metadata."""
        name = (model_name or "").lower()
        return any(hint in name for hint in cls._THINKING_MODEL_HINTS)

    def _is_thinking_model(self, model_identifier: str) -> bool:
        """Determine whether a model spends output tokens on reasoning.

        Resolution order (per user requirement - metadata, NOT name guessing):
        1. Provider metadata captured at discovery time and persisted in the
           selected-models list (the ``reasoning`` flag added by
           ``fetch_live_models``: OpenRouter ``reasoning`` field, Gemini
           ``thinking`` bool, Groq ``supported_features``). This is authoritative
           for models the user has added to the list.
        2. A live metadata fetch for the provider/model (cached per model id) when
           the model is not in the selected list - e.g. an ad-hoc query by id.
        3. Name hints only as a last resort for providers that publish no
           reasoning metadata (Groq returned none for its /models entries).
        """
        # 1. Persisted provider metadata from the selected-models list.
        try:
            for m in self.get_selected_models():
                if isinstance(m, dict) and m.get("id") == model_identifier and "reasoning" in m:
                    return bool(m.get("reasoning"))
        except Exception:
            pass

        # 2. Live provider metadata (cached) for models not in the selected list.
        try:
            meta = self._get_provider_model_metadata(model_identifier)
            if meta is not None:
                return bool(meta)
        except Exception:
            pass

        # 3. Name-hint last resort (provider gives us no metadata at all).
        _, model_name = self.parse_model_identifier(model_identifier)
        return self._is_thinking_model_name(model_name)

    def _get_provider_model_metadata(self, model_identifier: str) -> bool | None:
        """Live lookup of the reasoning capability from the provider's model list.

        Returns True/False when the provider publishes the flag for this model,
        None when the provider exposes no reasoning metadata for it.
        """
        provider, model_name = self.parse_model_identifier(model_identifier)
        if provider in AGENT_HARNESS_SPECS:
            return False
        if provider == "openrouter":
            data = self._cached_live_models.get("openrouter")
            if data is None:
                return None
            for m in data:
                if isinstance(m, dict) and m.get("id") == model_name:
                    # Presence of the `reasoning` field => reasoning-capable model.
                    return bool(m.get("reasoning"))
            return None
        if provider == "gemini":
            data = self._cached_live_models.get("gemini")
            if data is None:
                return None
            for m in data:
                if not isinstance(m, dict):
                    continue
                m_name = m.get("name", "")
                m_id = m_name.split("/")[-1] if m_name.startswith("models/") else m_name
                if m_id == model_name:
                    return bool(m.get("thinking"))
            return None
        if provider == "groq":
            data = self._cached_live_models.get("groq")
            if data is None:
                return None
            for m in data:
                if isinstance(m, dict) and m.get("id") == model_name:
                    return "reasoning" in (m.get("supported_features") or [])
            return None
        if provider in ("cline_pass", "cline"):
            data = self._cached_live_models.get("cline_pass")
            if data is None:
                return None
            for m in data:
                if not isinstance(m, dict):
                    continue
                m_id = m.get("id") or m.get("name") or ""
                if m_id == model_name or m_id == f"cline-pass/{model_name}" or f"cline-pass/{m_id}" == model_name:
                    return bool(
                        m.get("reasoning")
                        or m.get("supports_reasoning")
                        or "reasoning" in (m.get("capabilities") or [])
                    )
            return None
        return None

    async def _resolve_thinking_model(self, model_identifier: str) -> bool:
        """Resolve reasoning-model status, fetching live provider metadata on demand.

        Mirrors ``_is_thinking_model`` but performs a live metadata fetch (populating
        ``_cached_live_models``) when the model is neither in the selected list nor
        already cached, so ad-hoc queries get provider metadata too.
        """
        provider, _ = self.parse_model_identifier(model_identifier)
        if provider in AGENT_HARNESS_SPECS:
            return False

        # 1. Persisted selected-models metadata (authoritative for listed models).
        try:
            for m in self.get_selected_models():
                if isinstance(m, dict) and m.get("id") == model_identifier and "reasoning" in m:
                    return bool(m.get("reasoning"))
        except Exception:
            pass

        # 2. Cached provider metadata.
        cached = self._get_provider_model_metadata(model_identifier)
        if cached is not None:
            return cached

        # 3. Live fetch if the provider cache is cold, then retry.
        provider, _ = self.parse_model_identifier(model_identifier)
        if provider in ("openrouter", "gemini", "groq", "cline_pass"):
            try:
                await self.fetch_live_models(provider=provider)
                cached = self._get_provider_model_metadata(model_identifier)
                if cached is not None:
                    return cached
            except Exception:
                pass

        # 4. Name-hint last resort.
        return self._is_thinking_model_name(self.parse_model_identifier(model_identifier)[1])

    async def query_online_model(
        self,
        model_identifier: str,
        prompt: str,
        max_tokens: int = 4000,
        temperature: float = 0.2,
        custom_keys: dict[str, str] | None = None,
        request_source: str = "web",
        client_ip: str = "web",
        max_retries: int = 4,
        reasoning_estimate: int = 0,
        reasoning_budget: int = 0,
        benchmark_mode: str | None = None,
        thinking_override: bool | None = None,
        allow_continuation: bool = True,
    ) -> dict[str, Any]:
        """Queries the specified online provider.

        Thinking/reasoning models are handled specially: they consume output tokens
        for a ``<think>`` block / ``reasoning`` field before producing the answer, so
        a plain ``max_tokens`` reservation can truncate before any answer is written.
        For those models we (a) request a larger output budget so reasoning plus the
        answer fits, (b) inject a token/time budget warning into the prompt so the
        model knows to wrap up, and (c) if the completion is still cut off by the
        length limit, run one phase-2 continuation asking it to finish the answer.

        ``reasoning_estimate`` carries the per-test thinking need (tokens) from
        the benchmark suite (``_test_reasoning_estimate``). When set, the
        headroom is at least ``2 * reasoning_estimate`` - mirroring the suite's
        ``base + 2 * estimate`` cap for thinking runs - so a small base (e.g.
        8000 for a UI game needing ~4096 thinking tokens) still reserves room
        for the answer. ``reasoning_budget`` carries the run's UI-owned thinking
        budget (per-model profile, then [benchmark] default); it floors the
        headroom so a thinking model with no estimate still gets a full
        thinking phase plus answer room. No hardcoded token constants here:
        every number in the headroom math arrives from the caller.

        Every online query is tracked in the in-process request queue so the web
        dashboard can display it alongside local requests. Tracking is fully
        separate from the proxy's slot management: online queries never consume
        llama-server slots.
        """
        start_t = time.monotonic()
        provider, _ = self.parse_model_identifier(model_identifier)
        request_id = _make_request_id(model_identifier)
        start_online_request(
            request_id,
            model_identifier,
            provider,
            {"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens},
            request_source=request_source,
            client_ip=client_ip,
        )

        benchmark_code = benchmark_mode in {"code", "ui"}
        thinking_detected = await self._resolve_thinking_model(model_identifier)
        thinking = bool(thinking_override) if thinking_override is not None else thinking_detected
        if benchmark_code or thinking_override is False:
            thinking = False
            allow_continuation = False
        try:
            budget_floor = int(reasoning_budget or 0)
        except (TypeError, ValueError):
            budget_floor = 0
        try:
            estimate_headroom = 2 * int(reasoning_estimate or 0)
        except (TypeError, ValueError):
            estimate_headroom = 0
        try:
            requested_max_tokens = max(1, int(max_tokens))
        except (TypeError, ValueError):
            requested_max_tokens = 4000
        effective_max_tokens = requested_max_tokens
        if thinking:
            headroom = max(estimate_headroom, budget_floor, requested_max_tokens // 2)
            effective_max_tokens = min(requested_max_tokens + headroom, 65536)
        timeout = 180.0 if thinking else 120.0
        if provider in AGENT_HARNESS_SPECS or provider in {"cline", "opencode"}:
            timeout = max(timeout, 600.0)

        working_prompt = prompt
        if thinking:
            working_prompt = (
                f"{prompt}\n\n[System: You are a reasoning model with a token budget of "
                f"{effective_max_tokens} output tokens. Reason briefly, then provide your "
                f"final answer well before the budget is exhausted. Do not repeat yourself; "
                f"keep thinking concise and conclude within the limit.]"
            )

        result: dict[str, Any] = {
            "success": False,
            "latency": 0.0,
            "response": None,
            "tokens_generated": 0,
            "error": "Online request never executed.",
        }
        provider_timeouts = 0
        continuation_count = 0
        retry_count = 0
        for attempt in range(max_retries + 1):
            try:
                result = await self._query_online_model_impl(
                    model_identifier,
                    working_prompt,
                    effective_max_tokens,
                    temperature,
                    custom_keys,
                    request_timeout=timeout,
                    thinking_enabled=thinking,
                )
            except Exception as exc:
                result = {
                    "success": False,
                    "latency": time.monotonic() - start_t,
                    "response": None,
                    "tokens_generated": 0,
                    "error": f"Online request failed: {exc}",
                }
            # If a reasoning model still got cut off by the length limit, run one
            # phase-2 continuation asking it to finish the answer now. This recovers
            # responses whose entire budget was consumed by the think block.
            # Also fires when the budget was exhausted entirely inside the
            # provider's reasoning field (empty content, finish_reason=length,
            # reasoning text captured): that outcome is deterministic - plain
            # retries reproduce it forever - so the continuation IS the recovery.
            _length_cut = result.get("finish_reason") in ("length", "MAX_TOKENS", "max_tokens")
            if allow_continuation and result.get("success") and _length_cut:
                continuation = (
                    "\n\n[System: You ran out of tokens before finishing. Provide ONLY the "
                    "remaining final answer now, continuing exactly where you left off. Do not "
                    "reason or repeat anything already written - finish quickly.]"
                )
                continuation_count += 1
                try:
                    phase2 = await self._query_online_model_impl(
                        model_identifier,
                        f"{working_prompt}\n{result.get('response') or ''}\n{continuation}",
                        max(effective_max_tokens // 2, budget_floor, estimate_headroom),
                        temperature,
                        custom_keys,
                        request_timeout=timeout,
                        thinking_enabled=thinking,
                    )
                    if phase2.get("success") and phase2.get("response"):
                        result["response"] = (result.get("response") or "") + "\n" + phase2["response"]
                        result["tokens_generated"] = (result.get("tokens_generated") or 0) + (
                            phase2.get("tokens_generated") or 0
                        )
                        result["finish_reason"] = phase2.get("finish_reason") or "stop"
                except Exception as exc2:
                    print(f"[online] {provider} phase-2 continuation failed: {exc2}")
            elif allow_continuation and not result.get("success") and _length_cut and result.get("thinking"):
                # Deterministic exhaustion: every token went to reasoning and the
                # content came back empty. Ask for the final answer directly; if
                # that still fails, stop retrying - backoff cannot fix a full
                # reasoning field.
                continuation_count += 1
                try:
                    phase2 = await self._query_online_model_impl(
                        model_identifier,
                        f"{working_prompt}\n\n[System: Your previous attempt produced no "
                        f"final answer because reasoning used the entire token budget. "
                        f"Answer now with ONLY the complete final answer - no reasoning, "
                        f"no preamble, no restating the problem.]",
                        effective_max_tokens,
                        temperature,
                        custom_keys,
                        request_timeout=timeout,
                        thinking_enabled=thinking,
                    )
                    if phase2.get("success") and phase2.get("response"):
                        result.update(
                            {
                                "success": True,
                                "response": phase2["response"],
                                "thinking": result.get("thinking") or None,
                                "tokens_generated": (result.get("tokens_generated") or 0)
                                + (phase2.get("tokens_generated") or 0),
                                "finish_reason": phase2.get("finish_reason") or "stop",
                                "error": None,
                            }
                        )
                    else:
                        result["error"] = (
                            f"{result.get('error') or 'Empty response'} "
                            "(reasoning exhausted the output budget; direct-answer retry also failed)"
                        )
                        break
                except Exception as exc2:
                    print(f"[online] {provider} direct-answer retry failed: {exc2}")
                    break
            if benchmark_code and _length_cut and not str(result.get("response") or "").strip():
                break
            # Retry transient free-tier failures (empty/length-truncated completions,
            # DNS/network blips, timeouts, 429/5xx) instead of scoring them as a miss.
            if self._is_provider_timeout_failure(result):
                provider_timeouts += 1
                if provider_timeouts >= 2:
                    break
            if not self._is_retryable_online_failure(result) or attempt >= max_retries:
                break
            # Exponential backoff with jitter; honor a provider Retry-After when present.
            # Free-tier endpoints (OpenRouter) throttle for tens of seconds and return
            # empty 200 completions, so short fixed backoffs cause false-negative empties.
            retry_after = result.get("retry_after")
            try:
                retry_after = float(retry_after) if retry_after else 0.0
            except (TypeError, ValueError):
                retry_after = 0.0
            backoff = min(120.0, max(5.0 * (2**attempt), retry_after)) + (attempt + 1) * 0.5
            print(
                f"[online] {provider} attempt {attempt + 1} returned a retryable failure "
                f"({result.get('error')}); retrying in {backoff:.1f}s"
            )
            retry_count += 1
            await asyncio.sleep(backoff)

        result["latency"] = time.monotonic() - start_t
        if benchmark_mode is not None:
            result.update(
                {
                    "benchmark_mode": benchmark_mode,
                    "requested_max_tokens": requested_max_tokens,
                    "effective_max_tokens": effective_max_tokens,
                    "reasoning_enabled": thinking,
                    "provider_thinking": thinking_detected,
                    "reasoning_budget": budget_floor if thinking else 0,
                    "continuation_count": continuation_count,
                    "retry_count": retry_count,
                    "finish_reason": result.get("finish_reason"),
                    "response_chars": len(result.get("response") or ""),
                    "thinking_chars": len(result.get("thinking") or ""),
                }
            )
        complete_online_request(request_id, result)
        return result

    @staticmethod
    def _is_provider_timeout_failure(result: dict) -> bool:
        if result.get("success"):
            return False
        error = (result.get("error") or "").lower()
        return "http 504" in error or (
            "embedded provider error" in error
            and any(token in error for token in ("504", "timeout", "timed out"))
        )

    @staticmethod
    def _is_retryable_online_failure(result: dict) -> bool:
        """True for failures that are transient (provider-side) and worth one retry.

        Covers empty/length-truncated completions from free tiers, DNS/network errors,
        timeouts, and rate-limit / 5xx responses. Permanent failures (auth, bad key,
        unknown model, malformed request) are NOT retried.
        """
        if result.get("success"):
            return False
        err = (result.get("error") or "").lower()
        embedded = re.search(r"embedded provider error \(code=([^,]*), status=([^,]*), error_type=", err)
        if embedded:
            codes = {int(value.strip()) for value in embedded.groups() if re.fullmatch(r"\s*\d{3}\s*", value)}
        else:
            codes = {int(code) for code in re.findall(r"\bhttp\s+(\d{3})\b", err)}
        if codes & {401, 403}:
            return False
        if codes & {429, 500, 502, 503, 504}:
            return True
        retryable_tokens = (
            "empty response",
            "no choices",
            "temporary failure in name resolution",
            "name or service not known",
            "timeout",
            "timed out",
        )
        return any(tok in err for tok in retryable_tokens)

    @staticmethod
    def _format_http_error(label: str, status_code: int, err_msg: str) -> str:
        """Format a provider HTTP error, keeping rate limits user-actionable."""
        if status_code == 429:
            return (
                f"{label} rate limit exceeded (HTTP 429). "
                "Check your service usage and rate limits in the provider dashboard, "
                "or wait for the current quota window to reset."
            )
        return f"{label} HTTP {status_code}: {err_msg}"

    async def _query_online_model_impl(
        self,
        model_identifier: str,
        prompt: str,
        max_tokens: int = 4000,
        temperature: float = 0.2,
        custom_keys: dict[str, str] | None = None,
        request_timeout: float = 120.0,
        thinking_enabled: bool = True,
    ) -> dict[str, Any]:
        """Queries the specified online provider."""
        provider, model_name = self.parse_model_identifier(model_identifier)
        custom = custom_keys or {}

        start_t = time.time()
        try:
            if provider == "openrouter":
                api_key = custom.get("openrouter_api_key") or self.openrouter_api_key
                if not api_key:
                    return {
                        "success": False,
                        "latency": 0.0,
                        "response": None,
                        "tokens_generated": 0,
                        "error": "OpenRouter API Key not configured. Set OPENROUTER_API_KEY in Settings.",
                    }

                headers = {
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                    "HTTP-Referer": "https://openclaw.ai",
                    "X-Title": "OpenClaw",
                    "X-OpenRouter-Categories": "cli-agent,personal-agent,programming-app",
                    "X-OpenRouter-App-Visibility": "hidden",
                }
                payload = {
                    "model": model_name,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "stream": False,
                    "think": thinking_enabled,
                }
                async with httpx.AsyncClient(timeout=request_timeout) as client:
                    resp = await client.post(
                        "https://openrouter.ai/api/v1/chat/completions",
                        headers=headers,
                        json=payload,
                    )
                    latency = time.time() - start_t
                    if resp.status_code == 200:
                        data, decode_err = self._decode_json_response(resp, "OpenRouter")
                        if data is None or decode_err:
                            return decode_err or {
                                "success": False,
                                "latency": latency,
                                "response": None,
                                "tokens_generated": 0,
                                "error": "OpenRouter returned an empty response body.",
                            }
                        tokens = data.get("usage", {}).get("completion_tokens", 0)
                        content, thinking, finish, cerr = self._extract_online_content(data, "OpenRouter")
                        if cerr:
                            return {
                                "success": False,
                                "latency": latency,
                                "response": None,
                                "thinking": thinking,
                                "tokens_generated": 0,
                                "finish_reason": finish,
                                "error": cerr,
                            }
                        return {
                            "success": True,
                            "latency": latency,
                            "response": content,
                            "thinking": thinking,
                            "finish_reason": finish,
                            "tokens_generated": tokens,
                            "error": None,
                        }
                    retry_after = resp.headers.get("Retry-After")
                    try:
                        err_data = resp.json()
                        err_msg = err_data.get("error", {}).get("message") or err_data.get("message") or resp.text[:300]
                    except Exception:
                        err_msg = resp.text[:300]
                    fail = {
                        "success": False,
                        "latency": latency,
                        "response": None,
                        "tokens_generated": 0,
                        "error": self._format_http_error("OpenRouter", resp.status_code, err_msg),
                    }
                    if retry_after:
                        fail["retry_after"] = retry_after
                    return fail

            elif provider == "huggingface":
                api_key = custom.get("huggingface_token") or self.huggingface_token
                if not api_key:
                    return {
                        "success": False,
                        "latency": 0.0,
                        "response": None,
                        "tokens_generated": 0,
                        "error": "Hugging Face Token not configured. Set HUGGING_FACE_TOKEN in Settings.",
                    }

                headers = {
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                }
                payload = {
                    "model": model_name,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                }
                async with httpx.AsyncClient(timeout=request_timeout) as client:
                    # Hugging Face Inference Providers router: the model is passed
                    # in the request body (not the URL path). The legacy
                    # serverless api-inference.huggingface.co endpoint is being
                    # deprecated/blocked, so the router is the supported path.
                    url = os.getenv("HUGGINGFACE_ROUTER_URL", "https://router.huggingface.co/v1/chat/completions")
                    last_err = ""
                    last_status = 0
                    try:
                        resp = await client.post(url, headers=headers, json=payload)
                        last_status = resp.status_code
                        latency = time.time() - start_t
                        if resp.status_code == 200:
                            data, decode_err = self._decode_json_response(resp, "Hugging Face")
                            if data is None or decode_err:
                                return decode_err or {
                                    "success": False,
                                    "latency": latency,
                                    "response": None,
                                    "tokens_generated": 0,
                                    "error": "Hugging Face returned an empty response body.",
                                }
                            # The HF router returns HTTP 200 with {"error": "..."}
                            # when the account has no remaining credits or the
                            # model/provider is unavailable. Treat that as a
                            # failure, not a successful empty completion.
                            err_field = data.get("error")
                            if err_field is not None:
                                if isinstance(err_field, dict):
                                    err_field = err_field.get("message") or str(err_field)
                                return {
                                    "success": False,
                                    "latency": latency,
                                    "response": None,
                                    "tokens_generated": 0,
                                    "error": f"Hugging Face: {err_field}",
                                }
                            tokens = data.get("usage", {}).get("completion_tokens", 0)
                            content, thinking, finish, cerr = self._extract_online_content(data, "Hugging Face")
                            if cerr:
                                return {
                                    "success": False,
                                    "latency": latency,
                                    "response": None,
                                    "thinking": thinking,
                                    "tokens_generated": 0,
                                    "finish_reason": finish,
                                    "error": cerr,
                                }
                            return {
                                "success": True,
                                "latency": latency,
                                "response": content,
                                "thinking": thinking,
                                "finish_reason": finish,
                                "tokens_generated": tokens,
                                "error": None,
                            }
                        try:
                            err_data = resp.json()
                            last_err = (
                                err_data.get("error", {}).get("message") or err_data.get("error") or resp.text[:300]
                            )
                        except Exception:
                            last_err = resp.text[:300]
                    except Exception as e:
                        last_err = str(e)
                    return {
                        "success": False,
                        "latency": time.time() - start_t,
                        "response": None,
                        "tokens_generated": 0,
                        "error": self._format_http_error("Hugging Face", last_status, last_err),
                    }

            elif provider == "cloudflare":
                api_token = custom.get("cloudflare_api_token") or self.cloudflare_api_token
                account_id = custom.get("cloudflare_account_id") or self.cloudflare_account_id
                if not api_token or not account_id:
                    return {
                        "success": False,
                        "latency": 0.0,
                        "response": None,
                        "tokens_generated": 0,
                        "error": "Cloudflare credentials not configured. Set CLOUDFLARE_API_TOKEN & Account ID.",
                    }

                import urllib.parse

                clean_acc = urllib.parse.quote(str(account_id).strip(), safe="")
                clean_model = urllib.parse.quote(str(model_name).strip().lstrip("/"), safe="/@-")
                url = f"https://api.cloudflare.com/client/v4/accounts/{clean_acc}/ai/run/{clean_model}"
                headers = {
                    "Authorization": f"Bearer {api_token}",
                    "Content-Type": "application/json",
                }
                payload = {
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": max_tokens,
                    "stream": False,
                }
                async with httpx.AsyncClient(timeout=request_timeout) as client:
                    resp = await client.post(url, headers=headers, json=payload)
                    latency = time.time() - start_t
                    if resp.status_code == 200:
                        data, decode_err = self._decode_json_response(resp, "Cloudflare Workers AI")
                        if data is None or decode_err:
                            return decode_err or {
                                "success": False,
                                "latency": latency,
                                "response": None,
                                "tokens_generated": 0,
                                "error": "Cloudflare Workers AI returned an empty response body.",
                            }
                        # Cloudflare's v4 API returns failures as HTTP 200 with
                        # {"success": false, "errors": [{...}]}. Treat that as a
                        # failure rather than a successful empty completion.
                        if data.get("success") is False:
                            errs = data.get("errors", [])
                            msg = (
                                errs[0].get("message")
                                if errs and isinstance(errs[0], dict)
                                else data.get("error") or resp.text[:300]
                            )
                            return {
                                "success": False,
                                "latency": latency,
                                "response": None,
                                "tokens_generated": 0,
                                "error": f"Cloudflare Workers AI: {msg}",
                            }
                        result = data.get("result", {})
                        if isinstance(result, dict) and result.get("choices"):
                            tokens = (result.get("usage") or {}).get("completion_tokens", 0)
                            content, thinking, finish, cerr = self._extract_online_content(
                                result, "Cloudflare Workers AI"
                            )
                            if cerr:
                                return {
                                    "success": False,
                                    "latency": latency,
                                    "response": None,
                                    "thinking": thinking,
                                    "tokens_generated": 0,
                                    "finish_reason": finish,
                                    "error": cerr,
                                }
                            return {
                                "success": True,
                                "latency": latency,
                                "response": content,
                                "thinking": thinking,
                                "finish_reason": finish,
                                "tokens_generated": tokens or len((content or "").split()),
                                "error": None,
                            }
                        content = result.get("response", "") if isinstance(result, dict) else ""
                        if not content:
                            return {
                                "success": False,
                                "latency": latency,
                                "response": None,
                                "tokens_generated": 0,
                                "error": "Cloudflare Workers AI returned an empty response.",
                            }
                        return {
                            "success": True,
                            "latency": latency,
                            "response": content,
                            "tokens_generated": len(content.split()),
                            "error": None,
                        }
                    try:
                        err_data = resp.json()
                        err_msg = (
                            err_data.get("errors", [{}])[0].get("message") or err_data.get("error") or resp.text[:300]
                        )
                    except Exception:
                        err_msg = resp.text[:300]
                    return {
                        "success": False,
                        "latency": latency,
                        "response": None,
                        "tokens_generated": 0,
                        "error": self._format_http_error("Cloudflare Workers AI", resp.status_code, err_msg),
                    }

            elif provider == "opencode_zen":
                api_key = custom.get("opencode_zen_api_key") or self.opencode_zen_api_key
                base_url = custom.get("opencode_zen_base_url") or self.opencode_zen_base_url
                if not base_url:
                    return {
                        "success": False,
                        "latency": 0.0,
                        "response": None,
                        "tokens_generated": 0,
                        "error": "OpenCode Zen base URL not configured. Set OPENCODE_ZEN_BASE_URL in Settings.",
                    }
                base_url = base_url.rstrip("/")
                headers = _opencode_zen_headers(api_key)
                payload = {
                    "model": model_name,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "stream": False,
                }
                async with httpx.AsyncClient(timeout=request_timeout) as client:
                    resp = await client.post(
                        f"{base_url}/chat/completions",
                        headers=headers,
                        json=payload,
                    )
                    latency = time.time() - start_t
                    if resp.status_code == 200:
                        data, decode_err = self._decode_json_response(resp, "OpenCode Zen")
                        if data is None or decode_err:
                            return decode_err or {
                                "success": False,
                                "latency": latency,
                                "response": None,
                                "tokens_generated": 0,
                                "error": "OpenCode Zen returned an empty response body.",
                            }
                        tokens = data.get("usage", {}).get("completion_tokens", 0)
                        content, thinking, finish, cerr = self._extract_online_content(data, "OpenCode Zen")
                        if cerr:
                            return {
                                "success": False,
                                "latency": latency,
                                "response": None,
                                "thinking": thinking,
                                "tokens_generated": 0,
                                "finish_reason": finish,
                                "error": cerr,
                            }
                        return {
                            "success": True,
                            "latency": latency,
                            "response": content,
                            "thinking": thinking,
                            "finish_reason": finish,
                            "tokens_generated": tokens,
                            "error": None,
                        }
                    try:
                        err_data = resp.json()
                        err_msg = err_data.get("error", {}).get("message") or err_data.get("message") or resp.text[:300]
                    except Exception:
                        err_msg = resp.text[:300]
                    # Zen's free tier only answers when the request comes from the
                    # real OpenCode client (HTTP 403), or when a saved paid Zen key
                    # has expired (HTTP 401) on a -free model. Fall back to the CLI
                    # path so free models still work instead of failing the benchmark.
                    is_free_zen = "-free" in model_name.lower() or ":free" in model_name.lower()
                    if (
                        resp.status_code == 403
                        and ("within opencode" in err_msg.lower() or "free tier" in err_msg.lower())
                    ) or (resp.status_code in (401, 403) and is_free_zen):
                        return await self._query_opencode_cli(
                            model_name,
                            prompt,
                            max_tokens=max_tokens,
                            temperature=temperature,
                            request_timeout=request_timeout,
                            start_t=start_t,
                        )
                    return {
                        "success": False,
                        "latency": latency,
                        "response": None,
                        "tokens_generated": 0,
                        "error": self._format_http_error("OpenCode Zen", resp.status_code, err_msg),
                    }

            elif provider == "groq":
                api_key = custom.get("groq_api_key") or self.groq_api_key
                if not api_key:
                    return {
                        "success": False,
                        "latency": 0.0,
                        "response": None,
                        "tokens_generated": 0,
                        "error": "Groq API Key not configured. Set GROQ_API_KEY in Settings.",
                    }

                headers = {
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                }
                payload = {
                    "model": model_name,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "stream": False,
                }
                async with httpx.AsyncClient(timeout=request_timeout) as client:
                    resp = await client.post(
                        "https://api.groq.com/openai/v1/chat/completions",
                        headers=headers,
                        json=payload,
                    )
                    latency = time.time() - start_t
                    if resp.status_code == 200:
                        data, decode_err = self._decode_json_response(resp, "Groq")
                        if data is None or decode_err:
                            return decode_err or {
                                "success": False,
                                "latency": latency,
                                "response": None,
                                "tokens_generated": 0,
                                "error": "Groq returned an empty response body.",
                            }
                        tokens = data.get("usage", {}).get("completion_tokens", 0)
                        content, thinking, finish, cerr = self._extract_online_content(data, "Groq")
                        if cerr:
                            return {
                                "success": False,
                                "latency": latency,
                                "response": None,
                                "thinking": thinking,
                                "tokens_generated": 0,
                                "finish_reason": finish,
                                "error": cerr,
                            }
                        return {
                            "success": True,
                            "latency": latency,
                            "response": content,
                            "thinking": thinking,
                            "finish_reason": finish,
                            "tokens_generated": tokens,
                            "error": None,
                        }
                    try:
                        err_data = resp.json()
                        err_msg = err_data.get("error", {}).get("message") or err_data.get("message") or resp.text[:300]
                    except Exception:
                        err_msg = resp.text[:300]
                    return {
                        "success": False,
                        "latency": latency,
                        "response": None,
                        "tokens_generated": 0,
                        "error": self._format_http_error("Groq", resp.status_code, err_msg),
                    }

            elif provider == "orcarouter":
                api_key = custom.get("orcarouter_api_key") or self.orcarouter_api_key
                if not api_key:
                    return {
                        "success": False,
                        "latency": 0.0,
                        "response": None,
                        "tokens_generated": 0,
                        "error": "OrcaRouter API Key not configured. Set ORCAROUTER_API_KEY in Settings.",
                    }

                headers = {
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                }
                payload = {
                    "model": model_name,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "stream": False,
                }
                async with httpx.AsyncClient(timeout=request_timeout) as client:
                    resp = await client.post(
                        "https://api.orcarouter.ai/v1/chat/completions",
                        headers=headers,
                        json=payload,
                    )
                    latency = time.time() - start_t
                    if resp.status_code == 200:
                        data, decode_err = self._decode_json_response(resp, "OrcaRouter")
                        if data is None or decode_err:
                            return decode_err or {
                                "success": False,
                                "latency": latency,
                                "response": None,
                                "tokens_generated": 0,
                                "error": "OrcaRouter returned an empty response body.",
                            }
                        tokens = data.get("usage", {}).get("completion_tokens", 0)
                        content, thinking, finish, cerr = self._extract_online_content(data, "OrcaRouter")
                        if cerr:
                            return {
                                "success": False,
                                "latency": latency,
                                "response": None,
                                "thinking": thinking,
                                "tokens_generated": 0,
                                "finish_reason": finish,
                                "error": cerr,
                            }
                        return {
                            "success": True,
                            "latency": latency,
                            "response": content,
                            "thinking": thinking,
                            "finish_reason": finish,
                            "tokens_generated": tokens,
                            "error": None,
                        }
                    try:
                        err_data = resp.json()
                        err_msg = err_data.get("error", {}).get("message") or err_data.get("message") or resp.text[:300]
                    except Exception:
                        err_msg = resp.text[:300]
                    return {
                        "success": False,
                        "latency": latency,
                        "response": None,
                        "tokens_generated": 0,
                        "error": self._format_http_error("OrcaRouter", resp.status_code, err_msg),
                    }

            elif provider == "cline_pass":
                api_key = custom.get("cline_api_key") or self.cline_api_key
                if not api_key:
                    return {
                        "success": False,
                        "latency": 0.0,
                        "response": None,
                        "tokens_generated": 0,
                        "error": "Cline API Key not configured. Set CLINE_API_KEY in Settings.",
                    }

                headers = {
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                }
                payload = {
                    "model": model_name,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "stream": False,
                }
                async with httpx.AsyncClient(timeout=request_timeout) as client:
                    resp = await client.post(
                        "https://api.cline.bot/api/v1/chat/completions",
                        headers=headers,
                        json=payload,
                    )
                    latency = time.time() - start_t
                    if resp.status_code == 200:
                        data, decode_err = self._decode_json_response(resp, "Cline API")
                        if data is None or decode_err:
                            return decode_err or {
                                "success": False,
                                "latency": latency,
                                "response": None,
                                "tokens_generated": 0,
                                "error": "Cline API returned an empty response body.",
                            }
                        tokens = data.get("usage", {}).get("completion_tokens", 0)
                        content, thinking, finish, cerr = self._extract_online_content(data, "Cline API")
                        if cerr:
                            return {
                                "success": False,
                                "latency": latency,
                                "response": None,
                                "thinking": thinking,
                                "tokens_generated": 0,
                                "finish_reason": finish,
                                "error": cerr,
                            }
                        return {
                            "success": True,
                            "latency": latency,
                            "response": content,
                            "thinking": thinking,
                            "finish_reason": finish,
                            "tokens_generated": tokens,
                            "error": None,
                        }
                    try:
                        err_data = resp.json()
                        err_msg = err_data.get("error", {}).get("message") or err_data.get("message") or resp.text[:300]
                    except Exception:
                        err_msg = resp.text[:300]
                    return {
                        "success": False,
                        "latency": latency,
                        "response": None,
                        "tokens_generated": 0,
                        "error": self._format_http_error("Cline API", resp.status_code, err_msg),
                    }

            elif provider == "gemini":
                api_key = custom.get("gemini_api_key") or self.gemini_api_key
                if not api_key:
                    return {
                        "success": False,
                        "latency": 0.0,
                        "response": None,
                        "tokens_generated": 0,
                        "error": "Gemini API Key not configured. Set GEMINI_API_KEY in Settings.",
                    }

                headers = {
                    "x-goog-api-key": api_key,
                    "Content-Type": "application/json",
                }
                payload = {
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {
                        "maxOutputTokens": max_tokens,
                        "temperature": temperature,
                    },
                }
                async with httpx.AsyncClient(timeout=request_timeout) as client:
                    resp = await client.post(
                        f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent",
                        headers=headers,
                        json=payload,
                    )
                    latency = time.time() - start_t
                    if resp.status_code == 200:
                        data, decode_err = self._decode_json_response(resp, "Gemini")
                        if data is None or decode_err:
                            return decode_err or {
                                "success": False,
                                "latency": latency,
                                "response": None,
                                "tokens_generated": 0,
                                "error": "Gemini returned an empty response body.",
                            }
                        tokens = data.get("usageMetadata", {}).get("candidatesTokenCount", 0)
                        candidates = data.get("candidates") or []
                        content = ""
                        finish_reason = ""
                        if candidates:
                            cand = candidates[0]
                            finish_reason = cand.get("finishReason", "")
                            parts = (cand.get("content") or {}).get("parts") or []
                            content = "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()
                        if not content:
                            return {
                                "success": False,
                                "latency": latency,
                                "response": None,
                                "tokens_generated": 0,
                                "finish_reason": finish_reason,
                                "error": (f"Gemini returned an empty response (finish_reason={finish_reason})"),
                            }
                        return {
                            "success": True,
                            "latency": latency,
                            "response": content,
                            "thinking": None,
                            "finish_reason": finish_reason,
                            "tokens_generated": tokens,
                            "error": None,
                        }
                    try:
                        err_data = resp.json()
                        err_msg = err_data.get("error", {}).get("message") or err_data.get("message") or resp.text[:300]
                    except Exception:
                        err_msg = resp.text[:300]
                    fail = {
                        "success": False,
                        "latency": latency,
                        "response": None,
                        "tokens_generated": 0,
                        "error": self._format_http_error("Gemini", resp.status_code, err_msg),
                    }
                    if resp.status_code == 429:
                        # Gemini's quota error embeds a precise retry hint
                        # ("Please retry in 43.08s") that we should honor instead
                        # of guessing. Pass it up so the retry backoff waits it out.
                        m = re.search(r"retry in ([\d.]+)\s*s", err_msg)
                        if m:
                            with suppress(ValueError):
                                fail["retry_after"] = float(m.group(1))
                    return fail

            elif provider == "cline":
                return await self._query_cline_cli(
                    model_name,
                    prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    request_timeout=request_timeout,
                    start_t=start_t,
                )

            elif provider == "opencode":
                return await self._query_opencode_cli(
                    model_name,
                    prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    request_timeout=request_timeout,
                    start_t=start_t,
                )

            elif provider in AGENT_HARNESS_SPECS:
                return await _query_harness_cli(
                    provider,
                    model_name,
                    prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    request_timeout=request_timeout,
                    start_t=start_t,
                )

            else:
                return {
                    "success": False,
                    "latency": 0.0,
                    "response": None,
                    "tokens_generated": 0,
                    "error": f"Unknown online provider '{provider}'",
                }

        except Exception as exc:
            return {
                "success": False,
                "latency": time.time() - start_t,
                "response": None,
                "tokens_generated": 0,
                "error": f"Online request failed: {exc}",
            }

    async def _query_opencode_cli(
        self,
        model_name: str,
        prompt: str,
        max_tokens: int = 4000,
        temperature: float = 0.2,
        request_timeout: float = 120.0,
        start_t: float | None = None,
    ) -> dict[str, Any]:
        """Query a model by shelling out to the local `opencode run` CLI.

        Used only for models under the ``opencode:`` prefix. OpenCode Zen's free
        tier rejects raw HTTP from outside the client (HTTP 403), so free models
        must originate from the real CLI. All other providers keep their existing
        HTTP paths in ``_query_online_model_impl``.

        Command shape (headless, one-shot, JSON events on stdout):
            opencode run -m <model> --format json --auto --pure <prompt>
        """
        import asyncio
        import shutil

        docker_image = os.getenv("OPENCODE_DOCKER_IMAGE", "").strip()
        native_bin = "opencode"
        if docker_image:
            if not shutil.which("docker"):
                return {
                    "success": False,
                    "latency": (time.time() - start_t) if start_t else 0.0,
                    "response": None,
                    "tokens_generated": 0,
                    "error": "OPENCODE_DOCKER_IMAGE is set but docker is not available on PATH.",
                }
            cmd_prefix = ["docker", "run", "--rm", "--network", "host", "-i"]
            if self.opencode_zen_api_key:
                cmd_prefix += ["-e", f"OPENCODE_ZEN_API_KEY={self.opencode_zen_api_key}"]
            if self.opencode_zen_base_url:
                cmd_prefix += ["-e", f"OPENCODE_ZEN_BASE_URL={self.opencode_zen_base_url}"]
            data_dir = os.getenv("OPENCODE_DATA_DIR", "").strip()
            if data_dir:
                cmd_prefix += ["-v", f"{data_dir}:/data"]
                cmd_prefix += ["-e", "XDG_DATA_HOME=/data"]
            cmd_prefix += [docker_image, native_bin]
        else:
            if not shutil.which(native_bin):
                return {
                    "success": False,
                    "latency": (time.time() - start_t) if start_t else 0.0,
                    "response": None,
                    "tokens_generated": 0,
                    "error": "opencode CLI not found on PATH. Install OpenCode or set OPENCODE_DOCKER_IMAGE.",
                }
            cmd_prefix = [native_bin]

        # CLI -m needs the provider-qualified id (opencode/mimo-...). Zen discovery
        # and the 403 fallback pass bare ids (mimo-...); those fail with a cryptic
        # server error unless the opencode/ namespace is prepended.
        cli_model = model_name.strip()
        if "/" not in cli_model and not cli_model.startswith("provider/"):
            cli_model = f"opencode/{cli_model}"

        cmd = [
            *cmd_prefix,
            "run",
            "-m",
            cli_model,
            "--format",
            "json",
            "--auto",
            "--pure",
            prompt,
        ]
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                stdout_b, stderr_b = await asyncio.wait_for(
                    proc.communicate(), timeout=request_timeout
                )
            except TimeoutError:
                with suppress(ProcessLookupError):
                    proc.kill()
                await proc.wait()
                return {
                    "success": False,
                    "latency": time.time() - (start_t or time.time()),
                    "response": None,
                    "tokens_generated": 0,
                    "error": f"opencode run timed out after {request_timeout:.0f}s (model={model_name}).",
                }
        except Exception as exc:
            return {
                "success": False,
                "latency": time.time() - (start_t or time.time()),
                "response": None,
                "tokens_generated": 0,
                "error": f"Failed to launch opencode CLI: {exc}",
            }

        stdout = (stdout_b or b"").decode("utf-8", errors="replace")
        stderr = (stderr_b or b"").decode("utf-8", errors="replace")
        latency = time.time() - (start_t or time.time())

        if proc.returncode not in (0, None) and not stdout.strip():
            err_tail = (stderr or stdout).strip()[-400:]
            return {
                "success": False,
                "latency": latency,
                "response": None,
                "tokens_generated": 0,
                "error": f"opencode run failed (exit {proc.returncode}): {err_tail or 'no output'}",
            }

        # Parse NDJSON events: concatenate type=text parts; capture token counts
        # from step_finish; map finish reason from step_finish.reason.
        texts: list[str] = []
        thinking_parts: list[str] = []
        tokens_out = 0
        finish: str | None = None
        cli_error: str | None = None
        for line in stdout.splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                evt = json.loads(line)
            except Exception:
                continue
            etype = evt.get("type")
            part = evt.get("part") or {}
            if etype == "text":
                texts.append(str(part.get("text") or ""))
            elif etype in ("thinking", "reasoning", "reasoning_delta"):
                delta = part.get("text") or part.get("thinking") or ""
                if delta:
                    thinking_parts.append(str(delta))
            elif etype == "step_finish":
                tok = part.get("tokens") or {}
                with suppress(TypeError, ValueError):
                    tokens_out = int(tok.get("output") or 0)
                reason = part.get("reason")
                if reason:
                    finish = str(reason)
            elif etype == "error" and not cli_error:
                err = evt.get("error") or {}
                if isinstance(err, dict):
                    msg = err.get("data", {}).get("message") or err.get("message") or ""
                    name = err.get("name") or ""
                    cli_error = ": ".join(x for x in (name, str(msg)) if x)
                else:
                    cli_error = str(err)

        content = "".join(texts).strip()
        if not content:
            # Fall back: some versions emit only non-JSON text on stdout.
            fallback = stdout.strip()
            if fallback and not fallback.startswith("{"):
                content = fallback
        if not content:
            detail = " ".join(x for x in (cli_error or "", (stderr or "").strip()[-400:]) if x)
            return {
                "success": False,
                "latency": latency,
                "response": None,
                "thinking": "\n".join(thinking_parts) or None,
                "tokens_generated": tokens_out,
                "finish_reason": finish,
                "error": (
                    f"opencode run returned empty text (model={cli_model}). "
                    f"{detail}"
                ).strip(),
            }

        if tokens_out <= 0:
            tokens_out = max(1, len(content) // 4)

        return {
            "success": True,
            "latency": latency,
            "response": content,
            "thinking": "\n".join(thinking_parts) or None,
            "finish_reason": finish or "stop",
            "tokens_generated": tokens_out,
            "error": None,
        }

    async def _query_cline_cli(
        self,
        model_name: str,
        prompt: str,
        max_tokens: int = 4000,
        temperature: float = 0.2,
        request_timeout: float = 600.0,
        start_t: float | None = None,
    ) -> dict[str, Any]:
        """Run a Cline CLI harness query, natively or in a disposable Docker container.

        The container path is enabled with ``CLINE_DOCKER_IMAGE``. It uses
        ``docker run --rm`` so the harness container disappears after the run,
        while Alpaca persists the returned transcript/result in the normal
        per-model result files. ``CLINE_DATA_DIR`` (host path) is mounted to
        /data inside the container so setup/state can be reused between runs.
        """
        import asyncio
        import shutil

        docker_image = os.getenv("CLINE_DOCKER_IMAGE", "").strip()
        data_dir = os.getenv("CLINE_DATA_DIR", "").strip()
        container_bin = os.getenv("CLINE_CONTAINER_BIN", "cline")
        native_bin = self.cline_bin or os.getenv("CLINE_BIN") or "cline"

        if docker_image:
            cmd_prefix = ["docker", "run", "--rm", "--network", "host", "-i"]
            if data_dir:
                cmd_prefix += ["-v", f"{data_dir}:/data"]
            if self.cline_api_key:
                cmd_prefix += ["-e", f"CLINE_API_KEY={self.cline_api_key}"]
            cmd_prefix += [docker_image, container_bin]
        else:
            if not shutil.which(native_bin):
                return {
                    "success": False,
                    "latency": (time.time() - start_t) if start_t else 0.0,
                    "response": None,
                    "tokens_generated": 0,
                    "error": (
                        "cline CLI not found on PATH. Install the Cline CLI, set CLINE_BIN, "
                        "or set CLINE_DOCKER_IMAGE to run the harness in a container."
                    ),
                }
            cmd_prefix = [native_bin]

        args = ["--json", "--yolo"]
        if data_dir:
            args += ["--data-dir", "/data" if docker_image else data_dir]
        cli_model = (model_name or "").strip()
        if cli_model and cli_model != "default":
            if "/" in cli_model:
                provider_part, model_part = cli_model.split("/", 1)
            else:
                provider_part, model_part = "", cli_model
            if provider_part:
                args += ["-P", provider_part]
            if model_part:
                args += ["-m", model_part]
        args += ["--", prompt]
        cmd = cmd_prefix + args

        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=request_timeout)
            except TimeoutError:
                with suppress(ProcessLookupError):
                    proc.kill()
                await proc.wait()
                return {
                    "success": False,
                    "latency": time.time() - (start_t or time.time()),
                    "response": None,
                    "tokens_generated": 0,
                    "error": f"cline harness timed out after {request_timeout:.0f}s (model={model_name}).",
                }
        except Exception as exc:
            return {
                "success": False,
                "latency": time.time() - (start_t or time.time()),
                "response": None,
                "tokens_generated": 0,
                "error": f"Failed to launch cline harness: {exc}",
            }

        stdout = (stdout_b or b"").decode("utf-8", errors="replace")
        stderr = (stderr_b or b"").decode("utf-8", errors="replace")
        latency = time.time() - (start_t or time.time())

        if proc.returncode not in (0, None) and not stdout.strip():
            err_tail = (stderr or stdout).strip()[-400:]
            return {
                "success": False,
                "latency": latency,
                "response": None,
                "tokens_generated": 0,
                "error": f"cline harness failed (exit {proc.returncode}): {err_tail or 'no output'}",
            }

        texts: list[str] = []
        thinking_parts: list[str] = []
        tokens_out = 0
        finish: str | None = None
        cli_error: str | None = None
        for line in stdout.splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                evt = json.loads(line)
            except Exception:
                continue
            etype = evt.get("type")
            if etype == "agent_event":
                inner = evt.get("event") or {}
                text = inner.get("text") if isinstance(inner, dict) else None
                if text:
                    texts.append(str(text))
            elif etype == "run_result":
                result = evt.get("result") or evt.get("text") or ""
                if result and not texts:
                    texts.append(str(result))
                usage = evt.get("usage") or {}
                if isinstance(usage, dict):
                    with suppress(TypeError, ValueError):
                        tokens_out = int(
                            usage.get("output_tokens")
                            or usage.get("completion_tokens")
                            or usage.get("total_tokens")
                            or tokens_out
                        )
                reason = evt.get("finishReason") or evt.get("finish_reason")
                if reason:
                    finish = str(reason)
                if evt.get("error") and not cli_error:
                    cli_error = str(evt.get("error"))
            elif etype in ("run_aborted", "error", "run_error") and not cli_error:
                err = evt.get("error") or evt.get("message") or evt.get("reason") or etype
                if isinstance(err, dict):
                    err = err.get("message") or err.get("data") or str(err)
                cli_error = str(err)

        content = "".join(texts).strip()
        if not content:
            fallback = stdout.strip()
            if fallback and not fallback.startswith("{"):
                content = fallback
        if not content:
            detail = " ".join(x for x in (cli_error or "", (stderr or "").strip()[-400:]) if x)
            return {
                "success": False,
                "latency": latency,
                "response": None,
                "thinking": "\n".join(thinking_parts) or None,
                "tokens_generated": tokens_out,
                "finish_reason": finish,
                "error": f"cline harness returned empty text (model={model_name}). {detail}".strip(),
            }

        if tokens_out <= 0:
            tokens_out = max(1, len(content) // 4)

        return {
            "success": True,
            "latency": latency,
            "response": content,
            "thinking": "\n".join(thinking_parts) or None,
            "finish_reason": finish or "stop",
            "tokens_generated": tokens_out,
            "error": None,
        }


# Global instance
online_model_provider = OnlineModelProvider()
