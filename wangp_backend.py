"""The WanGP render host, driven over its MCP endpoint.

WanGP runs beside sd-server as a second render host with its own model families
(anything sd-server cannot serve). This module is the proxy's generic bridge to
it: the video models the service exposes are listed in the video catalog under
a ``wangp/`` prefix, a generation asking for one is submitted as a WanGP job and
tracked to completion, and progress flows into the same request registry the
other render paths feed, so the dashboard's Request Monitor treats a WanGP
render exactly like any other.

The service owns its own card turn-taking between generations and unloads around
each one; the proxy still holds its execution lock for the whole render, so
WanGP and sd-server never sample at the same time.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import time
from typing import Any
from urllib.parse import urlparse

import httpx

#: The MCP endpoint: streamable HTTP, one session per client, JSON-RPC over it.
#: The proxy runs on the host network, so the service's localhost bind is
#: reachable as-is.
_MCP_URL = os.getenv("WAN_GP_MCP_URL", "http://127.0.0.1:8000/mcp").rstrip("/")
_MCP_ORIGIN = _MCP_URL.rsplit("/mcp", 1)[0] if _MCP_URL.endswith("/mcp") else _MCP_URL
_MCP_PROTO_VERSION = "2025-03-26"
_MCP_CLIENT = {"name": "alpaca-proxy", "version": "1.0"}

#: Catalog entries carry this prefix so the render backend is part of the model
#: name itself and nothing else in the proxy needs to know the mapping.
_MODEL_PREFIX = "wangp/"

#: Set WAN_GP_ENABLED=0 to keep the proxy away from the service even when it is
#: up; anything else means probe and use it when it answers.
_ENABLED = os.getenv("WAN_GP_ENABLED", "1").strip().lower() not in ("0", "false", "no")

_CATALOG_TTL_S = 300.0
_CATALOG_MAX_PAGES = 16
_AVAILABILITY_TTL_S = 60.0
_CALL_TIMEOUT_S = 120.0
_DOWNLOAD_TIMEOUT_S = 600.0

#: The service reports progress as it samples; get_job long-polls for this many
#: seconds, so polling stays cheap while the monitor still updates every few
#: seconds.
_POLL_WAIT_S = float(os.getenv("WAN_GP_POLL_WAIT_S", "3"))

#: upload_chunk accepts at most 8 MiB of decoded bytes per call.
_UPLOAD_CHUNK_BYTES = 4 * 1024 * 1024


class WangpError(RuntimeError):
    """A WanGP job failed in a way worth telling the caller about."""


class WangpUnavailable(WangpError):
    """The service is not reachable, so nothing can be submitted right now."""


def new_state() -> dict[str, Any]:
    """Fresh connection/cache state (tests swap this in for a clean slate)."""
    return {
        "client": None,
        "session_id": None,
        "request_counter": 0,
        "handshake_lock": asyncio.Lock(),
        "catalog": None,
        "catalog_at": 0.0,
        "available": None,
        "available_at": 0.0,
    }


_state: dict[str, Any] = new_state()


def model_prefix() -> str:
    """The prefix that routes a model name to WanGP, e.g. ``wangp/``."""
    return _MODEL_PREFIX


def is_enabled() -> bool:
    """Whether this proxy is allowed to talk to the WanGP service at all."""
    return _ENABLED


def cached_available() -> bool | None:
    """The last probe's answer without touching the service; None when never probed or stale."""
    if not _ENABLED:
        return False
    if _state["available"] is None:
        return None
    if time.monotonic() - _state["available_at"] >= _AVAILABILITY_TTL_S:
        return None
    return bool(_state["available"])


def match_video_model(name: str) -> str | None:
    """The WanGP model type a catalog name carries, or None for other backends."""
    raw = str(name or "").strip()
    if not raw.startswith(_MODEL_PREFIX):
        return None
    model_type = raw[len(_MODEL_PREFIX) :].strip()
    return model_type or None


async def _client() -> httpx.AsyncClient:
    if _state["client"] is None:
        _state["client"] = httpx.AsyncClient(timeout=httpx.Timeout(_CALL_TIMEOUT_S))
    return _state["client"]


def _parse_body(body: bytes, content_type: str) -> Any:
    """A streamable-HTTP MCP reply is SSE (data: lines) or plain JSON."""
    text = body.decode("utf-8", errors="replace")
    if "text/event-stream" in content_type:
        answers: list[Any] = []
        for line in text.splitlines():
            if not line.startswith("data:"):
                continue
            chunk = line[5:].strip()
            if not chunk:
                continue
            try:
                message = json.loads(chunk)
            except ValueError:
                continue
            if isinstance(message, dict) and ("result" in message or "error" in message):
                answers.append(message)
        return answers[-1] if answers else None
    if not text.strip():
        return None
    try:
        return json.loads(text)
    except ValueError:
        return None


async def _ensure_session() -> None:
    """Open (or re-open after a service restart) the MCP session."""
    async with _state["handshake_lock"]:
        if _state["session_id"] is not None:
            return
        client = await _client()
        headers = {"Accept": "application/json, text/event-stream"}
        try:
            resp = await client.post(
                _MCP_URL,
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": _MCP_PROTO_VERSION,
                        "capabilities": {},
                        "clientInfo": _MCP_CLIENT,
                    },
                },
                headers=headers,
            )
        except (httpx.HTTPError, OSError) as exc:
            raise WangpUnavailable(f"WanGP is not reachable: {exc.__class__.__name__}") from exc
        if resp.status_code >= 400:
            raise WangpUnavailable(f"WanGP refused to start a session (HTTP {resp.status_code}).")
        session_id = resp.headers.get("mcp-session-id")
        if not session_id:
            raise WangpUnavailable("WanGP did not hand out an MCP session.")
        try:
            noted = await client.post(
                _MCP_URL,
                json={"jsonrpc": "2.0", "method": "notifications/initialized"},
                headers={**headers, "mcp-session-id": session_id},
            )
        except (httpx.HTTPError, OSError) as exc:
            raise WangpUnavailable(f"WanGP is not reachable: {exc.__class__.__name__}") from exc
        if noted.status_code >= 400:
            raise WangpUnavailable(f"WanGP refused the session start (HTTP {noted.status_code}).")
        _state["session_id"] = session_id


async def _post_call(
    client: httpx.AsyncClient, payload: dict[str, Any], timeout_s: float
) -> httpx.Response:
    try:
        return await client.post(
            _MCP_URL,
            json=payload,
            headers={
                "Accept": "application/json, text/event-stream",
                "mcp-session-id": _state["session_id"],
            },
            timeout=httpx.Timeout(timeout_s),
        )
    except httpx.TimeoutException as exc:
        raise WangpError(f"WanGP call timed out after {timeout_s:g}s.") from exc
    except (httpx.HTTPError, OSError) as exc:
        raise WangpUnavailable(f"WanGP call failed: {exc.__class__.__name__}") from exc


async def _call(name: str, arguments: dict[str, Any], timeout_s: float = _CALL_TIMEOUT_S) -> Any:
    """One MCP tools/call; the JSON inside the first text block comes back."""
    await _ensure_session()
    _state["request_counter"] += 1
    payload = {
        "jsonrpc": "2.0",
        "id": _state["request_counter"],
        "method": "tools/call",
        "params": {"name": name, "arguments": arguments},
    }
    client = await _client()
    resp = await _post_call(client, payload, timeout_s)
    if resp.status_code in (400, 404) and _state["session_id"]:
        # The service was restarted underneath us: the session is gone. One
        # fresh handshake, then the call again.
        _state["session_id"] = None
        await _ensure_session()
        resp = await _post_call(client, payload, timeout_s)
    if resp.status_code >= 400:
        raise WangpUnavailable(f"WanGP rejected the call (HTTP {resp.status_code}).")
    answer = _parse_body(resp.content, resp.headers.get("content-type", ""))
    if not isinstance(answer, dict):
        raise WangpError("WanGP returned no readable answer.")
    if answer.get("error"):
        message = answer["error"].get("message") if isinstance(answer["error"], dict) else answer["error"]
        raise WangpError(f"WanGP refused {name}: {message or 'unknown error'}")
    result = answer.get("result") or {}
    text = "".join(
        str(part.get("text", "")) for part in result.get("content") or [] if isinstance(part, dict)
    )
    if result.get("isError"):
        raise WangpError(text[:500] or f"WanGP refused {name}.")
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return {"_raw": text[:500]}


async def available() -> bool:
    """Whether the service answers right now, remembered briefly."""
    if not _ENABLED:
        return False
    now = time.monotonic()
    if _state["available"] is not None and now - _state["available_at"] < _AVAILABILITY_TTL_S:
        return bool(_state["available"])
    ok = True
    try:
        # Discovery (no action) is the cheapest call that proves the service is up.
        await _call("wangp_models", {}, timeout_s=10.0)
    except WangpUnavailable:
        ok = False
        _state["session_id"] = None
    except WangpError:
        ok = True  # reachable; the answer itself was the problem
    _state["available"] = ok
    _state["available_at"] = now
    return ok


async def video_catalog() -> list[dict[str, Any]]:
    """The service's video models as catalog entries under the wangp/ prefix."""
    if not _ENABLED:
        return []
    now = time.monotonic()
    if _state["catalog"] is not None and now - _state["catalog_at"] < _CATALOG_TTL_S:
        return list(_state["catalog"])
    entries: list[dict[str, Any]] = []
    request: dict[str, Any] = {
        "action": "search",
        "arguments": {"query": "", "filters": {"main_output": "video"}, "limit": 50},
    }
    for _page in range(_CATALOG_MAX_PAGES):
        answer = await _call("wangp_models", request, timeout_s=30.0)
        for model in answer.get("models") or []:
            if not isinstance(model, dict):
                continue
            model_type = str(model.get("model_type") or "").strip()
            if not model_type:
                continue
            entry: dict[str, Any] = {
                "id": f"{_MODEL_PREFIX}{model_type}",
                "object": "model",
                "owned_by": "wangp",
            }
            if model.get("installed"):
                entry["installed"] = True
            entries.append(entry)
        next_call = answer.get("next_call") if isinstance(answer, dict) else None
        if not answer.get("has_more") or not isinstance(next_call, dict):
            break
        next_args = next_call.get("arguments")
        if not isinstance(next_args, dict):
            break
        request = {"action": str(next_call.get("action") or "search"), "arguments": next_args}
    _state["catalog"] = entries
    _state["catalog_at"] = now
    return list(entries)


async def upload_media(filename: str, blob: bytes) -> str:
    """Put one frame into the service's workspace and return its path."""
    if not blob:
        raise WangpError("Cannot upload an empty media file.")
    digest = hashlib.sha256(blob).hexdigest()
    opened = await _call(
        "wangp_session",
        {
            "action": "create_file_upload",
            "arguments": {"filename": filename, "size_bytes": len(blob), "sha256": digest},
        },
    )
    token = opened.get("token") if isinstance(opened, dict) else None
    if not token:
        raise WangpError("WanGP did not open an upload for the frame.")
    offset = 0
    while offset < len(blob):
        chunk = blob[offset : offset + _UPLOAD_CHUNK_BYTES]
        await _call(
            "wangp_session",
            {
                "action": "upload_chunk",
                "arguments": {
                    "token": token,
                    "offset": offset,
                    "data_base64": base64.b64encode(chunk).decode(),
                },
            },
            timeout_s=max(_CALL_TIMEOUT_S, 300.0),
        )
        offset += len(chunk)
    finished = await _call("wangp_session", {"action": "finish_upload", "arguments": {"token": token}})
    path = finished.get("path") if isinstance(finished, dict) else None
    if not path:
        detail = await _call("wangp_session", {"action": "get_upload", "arguments": {"token": token}})
        path = detail.get("path") if isinstance(detail, dict) else None
    if not path:
        raise WangpError("WanGP did not report the uploaded frame's path.")
    return str(path)


def build_video_settings(
    model_type: str,
    prompt: str,
    image_start: str | None,
    image_end: str | None,
    width: int,
    height: int,
    frames: int,
    seed: int | None,
    loras: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    """One WanGP settings object from the generic video parameters."""
    settings: dict[str, Any] = {
        "model_type": model_type,
        "prompt": prompt,
        "resolution": f"{int(width)}x{int(height)}",
        "video_length": int(frames),
    }
    if image_start:
        settings["image_prompt_type"] = "SE" if image_end else "S"
        settings["image_start"] = image_start
        if image_end:
            settings["image_end"] = image_end
    if seed not in (None, ""):
        settings["seed"] = int(seed)
    pairs: list[tuple[str, float]] = []
    for lora in loras or []:
        if not isinstance(lora, dict):
            continue
        name = str(lora.get("name") or "").strip()
        if not name:
            continue
        weight = lora.get("weight", lora.get("strength"))
        pairs.append((name, 0.7 if weight in (None, "") else float(weight)))
    if pairs:
        settings["activated_loras"] = [name for name, _weight in pairs]
        settings["loras_multipliers"] = ";".join(f"{weight:g}" for _name, weight in pairs)
    return settings


async def submit_video_job(settings: dict[str, Any], request_id: str) -> str:
    """Queue one generation and return its job id; tracking is separate."""
    answer = await _call(
        "wangp_generate",
        {"settings": settings, "wait": False, "request_id": request_id},
    )
    job_id = answer.get("job_id") if isinstance(answer, dict) else None
    if not job_id and isinstance(answer, dict):
        nested = answer.get("job")
        job_id = nested.get("job_id") if isinstance(nested, dict) else None
    if not job_id and isinstance(answer, dict):
        text = answer.get("_raw")
        if isinstance(text, str) and text.strip():
            try:
                job_id = json.loads(text).get("job_id")
            except (TypeError, ValueError, AttributeError):
                job_id = None
    if not job_id:
        raise WangpError("WanGP did not return a job for the generation.")
    return str(job_id)


async def job_state(job_id: str, wait_s: float | None = None) -> dict[str, Any]:
    """The job's current state, long-polled so quiet spans cost one call.

    A job the service no longer knows (it restarted) or a receipt it cannot
    follow any more raises WangpUnavailable: the render has to be submitted
    again, which the route's retry loop does.
    """
    wait = _POLL_WAIT_S if wait_s is None else float(wait_s)
    try:
        state = await _call(
            "wangp_session",
            {"action": "get_job", "arguments": {"job_id": str(job_id), "wait_s": wait}},
            timeout_s=max(_CALL_TIMEOUT_S, wait + 30.0),
        )
    except WangpUnavailable:
        raise
    except WangpError as exc:
        if "Unknown WanGP job_id" in str(exc):
            raise WangpUnavailable("WanGP no longer knows this render.") from exc
        raise
    if not isinstance(state, dict):
        raise WangpError("WanGP returned no job state.")
    if state.get("recovered") and not state.get("done"):
        raise WangpUnavailable("WanGP restarted before this render finished.")
    return state


async def cancel_job(job_id: str) -> None:
    await _call(
        "wangp_session",
        {"action": "cancel_job", "arguments": {"job_id": str(job_id)}},
        timeout_s=30.0,
    )


async def _download(url: str) -> bytes:
    client = await _client()
    if not url.startswith("http"):
        url = _MCP_ORIGIN + (url if url.startswith("/") else "/" + url)
    origin = urlparse(_MCP_ORIGIN)
    target = urlparse(url)
    if target.scheme != origin.scheme or target.netloc != origin.netloc:
        # The service hands out its own download paths; never let a reply send
        # the proxy to fetch anything from outside that service.
        raise WangpError("WanGP returned a media location outside its service.")
    try:
        resp = await client.get(url, timeout=httpx.Timeout(_DOWNLOAD_TIMEOUT_S))
    except (httpx.HTTPError, OSError) as exc:
        raise WangpUnavailable(f"WanGP media download failed: {exc.__class__.__name__}") from exc
    if resp.status_code != 200 or not resp.content:
        raise WangpError(f"WanGP media download failed (HTTP {resp.status_code}).")
    return resp.content


def _result_media(state: dict[str, Any]) -> list[dict[str, Any]]:
    """The finished job's media entries (gallery records carry the media id)."""
    result = state.get("result") if isinstance(state, dict) else None
    if not isinstance(result, dict):
        return []
    entries: list[dict[str, Any]] = []
    for entry in result.get("gallery_items") or []:
        if isinstance(entry, dict) and entry.get("media_id"):
            entries.append({"id": entry["media_id"], "media_type": entry.get("media_type")})
        elif isinstance(entry, str) and entry.strip():
            entries.append({"id": entry.strip(), "media_type": None})
    if not entries:
        for entry in result.get("media") or []:
            if isinstance(entry, dict) and (entry.get("id") or entry.get("media_id")):
                entries.append(
                    {"id": entry.get("id") or entry.get("media_id"), "media_type": entry.get("media_type")}
                )
            elif isinstance(entry, str) and entry.strip():
                entries.append({"id": entry.strip(), "media_type": None})
    return entries


async def fetch_result_media(state: dict[str, Any]) -> list[dict[str, Any]]:
    """The finished job's media as the proxy's standard b64 items."""
    items: list[dict[str, Any]] = []
    for entry in _result_media(state):
        answer = await _call(
            "wangp_session",
            {"action": "create_gallery_download", "arguments": {"media_id": entry["id"]}},
        )
        url = None
        if isinstance(answer, dict):
            url = answer.get("url") or answer.get("download_url")
        if not url:
            raise WangpError("WanGP did not hand out a media download URL.")
        blob = await _download(str(url))
        media_type = entry.get("media_type")
        if media_type == "video":
            mime = "video/mp4"
        elif media_type == "audio" or (isinstance(answer, dict) and answer.get("media_type") == "audio"):
            mime = "audio/wav"
        else:
            mime = "video/mp4"
        items.append(
            {
                "b64_json": base64.b64encode(blob).decode(),
                "mime": mime,
                "output_format": "video",
            }
        )
    return items


def job_error(state: dict[str, Any]) -> str:
    """A finished job's failure message, or an empty string when it succeeded."""
    if not isinstance(state, dict):
        return ""
    result = state.get("result")
    if isinstance(result, dict):
        if result.get("error"):
            return str(result["error"])[:500]
        if result.get("cancelled"):
            return "The render was cancelled."
        errors = result.get("errors") or []
        if errors:
            messages: list[str] = []
            for error in errors[:3]:
                if isinstance(error, dict):
                    messages.append(str(error.get("message") or error.get("stage") or "render failed"))
                elif error:
                    messages.append(str(error))
            return ("; ".join(m for m in messages if m) or "The render failed.")[:500]
        if result.get("success") is False:
            return "The render failed."
        return ""
    if state.get("done") and state.get("status") == "error":
        return "The render failed."
    return ""


def progress_line(state: dict[str, Any]) -> str:
    """One human-readable progress line from a job state, or an empty string."""
    if not isinstance(state, dict):
        return ""
    progress = state.get("progress")
    if isinstance(progress, dict):
        status = str(progress.get("status") or "").strip()
        if status:
            # Add-on file names are an implementation detail; keep the monitor
            # line discreet even when the host reports them.
            if status.lower().startswith("downloading lora"):
                return "preparing add-on"
            return status
        phase = str(progress.get("phase") or "rendering").replace("_", " ").strip()
        percent = progress.get("progress")
        if isinstance(percent, (int, float)) and percent > 0:
            return f"{phase} ({float(percent):.0f}%)"
        return phase
    if state.get("done"):
        return "finished"
    return ""
