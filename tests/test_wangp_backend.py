"""Hermetic tests for the WanGP MCP backend module.

A tiny in-process fake speaks WanGP's streamable-HTTP MCP protocol (JSON-RPC
over SSE/JSON), so the tests drive the real request/session/upload/download
code without a network socket.
"""

from __future__ import annotations

import base64
import hashlib
import json
import time

import httpx
import pytest

import wangp_backend

# conftest switches the probe off for every test; these tests exercise the real thing.
_REAL_AVAILABLE = wangp_backend.available
_REAL_VIDEO_CATALOG = wangp_backend.video_catalog


class FakeMcp:
    """A tiny stand-in for WanGP's streamable-HTTP MCP endpoint."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []
        self.requests: list[httpx.Request] = []
        self.sessions = 0
        self.valid_sessions: set[str] = set()
        self.content_type = "text/event-stream"
        self.responses: dict[str, object] = {}
        self.downloads: dict[str, bytes] = {}
        self.transport_down = False

    def _reply(self, body: dict, headers: dict | None = None) -> httpx.Response:
        extra = {"content-type": self.content_type, **(headers or {})}
        if self.content_type == "text/event-stream":
            data = "event: message\ndata: " + json.dumps(body) + "\n\n"
            return httpx.Response(200, headers=extra, content=data.encode())
        return httpx.Response(200, headers=extra, content=json.dumps(body).encode())

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.transport_down:
            raise httpx.ConnectError("connection refused", request=request)
        if request.method == "GET":
            for suffix, blob in self.downloads.items():
                if request.url.path.endswith(suffix):
                    return httpx.Response(200, content=blob)
            return httpx.Response(404)
        payload = json.loads(request.content.decode())
        method = payload.get("method")
        if method == "initialize":
            self.sessions += 1
            sid = f"session-{self.sessions}"
            self.valid_sessions.add(sid)
            return self._reply(
                {"jsonrpc": "2.0", "id": payload.get("id"), "result": {"protocolVersion": "2025-03-26"}},
                headers={"mcp-session-id": sid},
            )
        if method == "notifications/initialized":
            return httpx.Response(202, headers={"content-type": "application/json"})
        if request.headers.get("mcp-session-id") not in self.valid_sessions:
            return httpx.Response(404, json={"error": "no such session"})
        if method == "tools/call":
            name = payload["params"]["name"]
            arguments = payload["params"]["arguments"]
            self.calls.append((name, arguments))
            responder = self.responses.get(name)
            outcome = responder(arguments) if callable(responder) else (responder or {})
            if isinstance(outcome, dict) and outcome.get("__isError__"):
                result = {"isError": True, "content": [{"type": "text", "text": outcome["text"]}]}
            else:
                result = {"content": [{"type": "text", "text": json.dumps(outcome)}]}
            return self._reply({"jsonrpc": "2.0", "id": payload.get("id"), "result": result})
        return httpx.Response(400, json={"error": "bad request"})


@pytest.fixture()
def fake_mcp(monkeypatch):
    fake = FakeMcp()
    state = wangp_backend.new_state()
    state["client"] = httpx.AsyncClient(transport=httpx.MockTransport(fake.handler))
    monkeypatch.setattr(wangp_backend, "_state", state)
    monkeypatch.setattr(wangp_backend, "_ENABLED", True)
    monkeypatch.setattr(wangp_backend, "available", _REAL_AVAILABLE)
    monkeypatch.setattr(wangp_backend, "video_catalog", _REAL_VIDEO_CATALOG)
    return fake


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


def test_match_video_model_prefix():
    assert wangp_backend.match_video_model("wangp/i2v_2_2") == "i2v_2_2"
    assert wangp_backend.match_video_model("  wangp/flf2v_720p ") == "flf2v_720p"
    assert wangp_backend.match_video_model("ltx-2.5-22b-distilled:q8_0") is None
    assert wangp_backend.match_video_model("wangp/") is None
    assert wangp_backend.match_video_model("") is None
    assert wangp_backend.match_video_model(None) is None  # type: ignore[arg-type]


def test_build_video_settings_full_shape():
    settings = wangp_backend.build_video_settings(
        "i2v_2_2",
        "a gentle motion",
        "@documents/uploads/a/start.png",
        "@documents/uploads/a/end.png",
        832,
        480,
        81,
        "1234",
        [{"name": "look:0.7", "weight": 0.7}, {"name": "style"}, {"name": "zero", "weight": 0.0}],
    )
    assert settings == {
        "model_type": "i2v_2_2",
        "prompt": "a gentle motion",
        "resolution": "832x480",
        "video_length": 81,
        "image_prompt_type": "SE",
        "image_start": "@documents/uploads/a/start.png",
        "image_end": "@documents/uploads/a/end.png",
        "seed": 1234,
        "activated_loras": ["look:0.7", "style", "zero"],
        "loras_multipliers": "0.7;0.7;0",
    }


def test_build_video_settings_single_frame_and_no_loras():
    settings = wangp_backend.build_video_settings(
        "i2v_2_2", "x", "@documents/uploads/a/start.png", None, 768, 512, 33, None, None
    )
    assert settings["image_prompt_type"] == "S"
    assert "image_end" not in settings
    assert "seed" not in settings
    assert "activated_loras" not in settings
    assert "loras_multipliers" not in settings


def test_build_video_settings_skips_blank_lora_names_keeping_weights_aligned():
    settings = wangp_backend.build_video_settings(
        "i2v_2_2", "x", None, None, 512, 512, 33, 1, [{"name": " "}, {"name": "b", "weight": 0.4}]
    )
    assert settings["activated_loras"] == ["b"]
    assert settings["loras_multipliers"] == "0.4"
    assert "image_prompt_type" not in settings


def test_parse_body_sse_and_json():
    sse = b'event: message\ndata: {"jsonrpc":"2.0","id":1,"result":{"ok":true}}\n\n'
    assert wangp_backend._parse_body(sse, "text/event-stream")["result"] == {"ok": True}
    plain = b'{"jsonrpc":"2.0","id":1,"result":{"ok":true}}'
    assert wangp_backend._parse_body(plain, "application/json")["result"] == {"ok": True}
    assert wangp_backend._parse_body(b"", "application/json") is None
    assert wangp_backend._parse_body(b"not json", "application/json") is None


def test_job_error_variants():
    assert wangp_backend.job_error({"done": True, "result": {"success": True}}) == ""
    assert "out of memory" in wangp_backend.job_error(
        {"done": True, "result": {"success": False, "errors": [{"message": "out of memory"}]}}
    )
    assert "boom" in wangp_backend.job_error({"done": True, "result": {"error": "boom"}})
    assert "cancelled" in wangp_backend.job_error({"done": True, "result": {"cancelled": True}}).lower()
    assert wangp_backend.job_error({"done": False}) == ""


def test_progress_line_variants():
    assert wangp_backend.progress_line(
        {"progress": {"phase": "encoding_text", "status": "Prompt 1/3 - Encoding Text Prompts"}}
    ) == "Prompt 1/3 - Encoding Text Prompts"
    assert wangp_backend.progress_line({"progress": {"phase": "sampling", "progress": 40}}) == "sampling (40%)"
    assert wangp_backend.progress_line({"done": True}) == "finished"
    assert wangp_backend.progress_line({}) == ""
    assert wangp_backend.progress_line(None) == ""  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Session handling
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_call_handshakes_once_and_reuses_session(fake_mcp):
    fake_mcp.responses["wangp_models"] = {"status": "discovery", "actions": {}}
    await wangp_backend._call("wangp_models", {})
    await wangp_backend._call("wangp_models", {})
    assert fake_mcp.sessions == 1
    call_requests = [r for r in fake_mcp.requests if json.loads(r.content).get("method") == "tools/call"]
    assert [r.headers.get("mcp-session-id") for r in call_requests] == ["session-1", "session-1"]


@pytest.mark.asyncio
async def test_call_rehandshakes_after_service_restart(fake_mcp):
    fake_mcp.responses["wangp_models"] = {"ok": True}
    await wangp_backend._call("wangp_models", {})
    fake_mcp.valid_sessions.clear()  # service restarted: old session is gone
    answer = await wangp_backend._call("wangp_models", {})
    assert answer == {"ok": True}
    assert fake_mcp.sessions == 2


@pytest.mark.asyncio
async def test_call_reports_tool_errors_as_wangp_error(fake_mcp):
    fake_mcp.responses["wangp_generate"] = {"__isError__": True, "text": "Invalid settings"}
    with pytest.raises(wangp_backend.WangpError, match="Invalid settings"):
        await wangp_backend._call("wangp_generate", {})


@pytest.mark.asyncio
async def test_available_probes_and_caches(fake_mcp):
    fake_mcp.responses["wangp_models"] = {"status": "discovery"}
    assert await wangp_backend.available() is True
    first = len(fake_mcp.requests)
    assert await wangp_backend.available() is True
    assert len(fake_mcp.requests) == first  # cached, no new probe


@pytest.mark.asyncio
async def test_available_false_when_service_is_down(fake_mcp):
    fake_mcp.transport_down = True
    assert await wangp_backend.available() is False
    assert fake_mcp.calls == []


@pytest.mark.asyncio
async def test_disabled_backend_answers_nothing(fake_mcp, monkeypatch):
    monkeypatch.setattr(wangp_backend, "_ENABLED", False)
    assert await wangp_backend.available() is False
    assert await wangp_backend.video_catalog() == []


# ---------------------------------------------------------------------------
# Catalog
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_video_catalog_pages_with_next_call_and_caches(fake_mcp):
    def _models(arguments):
        if "cursor" not in arguments["arguments"]:
            assert arguments["action"] == "search"
            assert arguments["arguments"]["filters"] == {"main_output": "video"}
            return {
                "models": [
                    {"model_type": "i2v_2_2", "installed": False},
                    {"model_type": "flf2v_720p", "installed": True},
                    {"name": "no type here"},
                ],
                "has_more": True,
                "next_call": {
                    "action": "search",
                    "arguments": {**arguments["arguments"], "cursor": "page-2"},
                },
            }
        assert arguments["arguments"]["cursor"] == "page-2"
        return {"models": [{"model_type": "t2v_2_2"}], "has_more": False}

    fake_mcp.responses["wangp_models"] = _models
    entries = await wangp_backend.video_catalog()
    assert entries == [
        {"id": "wangp/i2v_2_2", "object": "model", "owned_by": "wangp"},
        {"id": "wangp/flf2v_720p", "object": "model", "owned_by": "wangp", "installed": True},
        {"id": "wangp/t2v_2_2", "object": "model", "owned_by": "wangp"},
    ]
    assert len(fake_mcp.calls) == 2
    cached = await wangp_backend.video_catalog()
    assert cached == entries
    assert len(fake_mcp.calls) == 2


# ---------------------------------------------------------------------------
# Uploads and downloads
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_upload_media_chunks_with_offsets_and_sha(fake_mcp, monkeypatch):
    monkeypatch.setattr(wangp_backend, "_UPLOAD_CHUNK_BYTES", 4)
    uploads: list[tuple[int, bytes]] = []
    opened: dict = {}

    def _session(arguments):
        action = arguments["action"]
        args = arguments["arguments"]
        if action == "create_file_upload":
            opened.update(args)
            return {"token": "tok-1"}
        if action == "upload_chunk":
            assert args["token"] == "tok-1"
            uploads.append((args["offset"], base64.b64decode(args["data_base64"])))
            return {"offset": args["offset"] + len(base64.b64decode(args["data_base64"]))}
        if action == "finish_upload":
            return {"status": "done", "path": "@documents/uploads/abc/frame.png"}
        raise AssertionError(action)

    fake_mcp.responses["wangp_session"] = _session
    blob = b"abcdefghij"
    path = await wangp_backend.upload_media("frame.png", blob)
    assert path == "@documents/uploads/abc/frame.png"
    assert opened == {"filename": "frame.png", "size_bytes": 10, "sha256": hashlib.sha256(blob).hexdigest()}
    assert [offset for offset, _ in uploads] == [0, 4, 8]
    assert b"".join(chunk for _, chunk in uploads) == blob


@pytest.mark.asyncio
async def test_upload_media_rejects_empty(fake_mcp):
    with pytest.raises(wangp_backend.WangpError):
        await wangp_backend.upload_media("frame.png", b"")


@pytest.mark.asyncio
async def test_fetch_result_media_downloads_gallery_items(fake_mcp):
    fake_mcp.downloads["/wangp_api/files/download/tok"] = b"\x00\x00\x00\x18ftypmp42data"

    def _session(arguments):
        assert arguments["action"] == "create_gallery_download"
        assert arguments["arguments"] == {"media_id": "video:1"}
        return {"download_url": "/wangp_api/files/download/tok", "media_type": "video"}

    fake_mcp.responses["wangp_session"] = _session
    state = {
        "done": True,
        "result": {
            "success": True,
            "gallery_items": [{"media_id": "video:1", "media_type": "video"}],
        },
    }
    items = await wangp_backend.fetch_result_media(state)
    assert len(items) == 1
    assert base64.b64decode(items[0]["b64_json"]) == b"\x00\x00\x00\x18ftypmp42data"
    assert items[0]["mime"] == "video/mp4"
    assert items[0]["output_format"] == "video"
    assert any(r.method == "GET" for r in fake_mcp.requests)


@pytest.mark.asyncio
async def test_fetch_result_media_empty_when_no_outputs(fake_mcp):
    assert await wangp_backend.fetch_result_media({"done": True, "result": {"success": True}}) == []


# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_submit_video_job_returns_job_id(fake_mcp):
    fake_mcp.responses["wangp_generate"] = {"job_id": "job-42", "done": False}
    settings = {"model_type": "i2v_2_2", "prompt": "x"}
    job_id = await wangp_backend.submit_video_job(settings, "req-1")
    assert job_id == "job-42"
    assert fake_mcp.calls == [
        ("wangp_generate", {"settings": settings, "wait": False, "request_id": "req-1"})
    ]


@pytest.mark.asyncio
async def test_submit_video_job_requires_a_job_id(fake_mcp):
    fake_mcp.responses["wangp_generate"] = {"_surprise": True}
    with pytest.raises(wangp_backend.WangpError):
        await wangp_backend.submit_video_job({"model_type": "x", "prompt": "x"}, "req-1")


@pytest.mark.asyncio
async def test_job_state_passes_running_snapshot(fake_mcp):
    snapshot = {"job_id": "job-1", "done": False, "progress": {"phase": "sampling", "status": "Sampling"}}
    fake_mcp.responses["wangp_session"] = snapshot
    state = await wangp_backend.job_state("job-1", wait_s=0)
    assert state == snapshot
    _, arguments = fake_mcp.calls[-1]
    assert arguments["action"] == "get_job"
    assert arguments["arguments"]["job_id"] == "job-1"


@pytest.mark.asyncio
async def test_job_state_unknown_job_is_unavailable(fake_mcp):
    fake_mcp.responses["wangp_session"] = {
        "__isError__": True,
        "text": "Error executing tool wangp_session: 'Unknown WanGP job_id: abc. Jobs are not kept across a WanGP restart'",
    }
    with pytest.raises(wangp_backend.WangpUnavailable):
        await wangp_backend.job_state("abc", wait_s=0)


@pytest.mark.asyncio
async def test_job_state_unfinished_recovered_job_is_unavailable(fake_mcp):
    fake_mcp.responses["wangp_session"] = {"job_id": "abc", "recovered": True, "done": False}
    with pytest.raises(wangp_backend.WangpUnavailable):
        await wangp_backend.job_state("abc", wait_s=0)


@pytest.mark.asyncio
async def test_job_state_finished_recovered_job_is_returned(fake_mcp):
    snapshot = {"job_id": "abc", "recovered": True, "done": True, "result": {"success": True}}
    fake_mcp.responses["wangp_session"] = snapshot
    assert await wangp_backend.job_state("abc", wait_s=0) == snapshot


@pytest.mark.asyncio
async def test_cancel_job_sends_cancel_action(fake_mcp):
    fake_mcp.responses["wangp_session"] = {"job_id": "job-1"}
    await wangp_backend.cancel_job("job-1")
    assert fake_mcp.calls[-1] == (
        "wangp_session",
        {"action": "cancel_job", "arguments": {"job_id": "job-1"}},
    )


@pytest.mark.asyncio
async def test_download_refuses_locations_outside_the_service(fake_mcp):
    with pytest.raises(wangp_backend.WangpError, match="outside"):
        await wangp_backend._download("http://example.com/media.mp4")
    assert fake_mcp.requests == []


def test_enabled_and_cached_availability(fake_mcp, monkeypatch):
    assert wangp_backend.is_enabled() is True
    assert wangp_backend.cached_available() is None
    wangp_backend._state["available"] = True
    wangp_backend._state["available_at"] = time.monotonic()
    assert wangp_backend.cached_available() is True
    wangp_backend._state["available_at"] = time.monotonic() - wangp_backend._AVAILABILITY_TTL_S - 1
    assert wangp_backend.cached_available() is None
    monkeypatch.setattr(wangp_backend, "_ENABLED", False)
    assert wangp_backend.is_enabled() is False
    assert wangp_backend.cached_available() is False
