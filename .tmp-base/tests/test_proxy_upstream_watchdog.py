"""First-response watchdog and observability tests for the /v1/chat/completions proxy path.

Regression coverage for the Guardian vision park: an engine that accepts a request
but never answers used to park the slot and every queued request behind it with no
log line, no error, and no timeout. The watchdog must fail such requests promptly
with a retryable 503, release the slot, and kick off engine recovery - while
leaving voice/high-priority preemption and normal traffic untouched.
"""

import asyncio
import importlib.util
import json
import os
import pathlib
import tempfile
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import Request

with tempfile.TemporaryDirectory() as _tmpdir:
    os.environ.setdefault("GRAMMAR_REGISTRY_DIR", os.path.join(_tmpdir, "grammars"))
    os.environ.setdefault("SCHEMA_REGISTRY_DIR", os.path.join(_tmpdir, "schemas"))
    _MODULE_PATH = pathlib.Path(__file__).resolve().parent.parent / "alpaca-proxy.py"
    _SPEC = importlib.util.spec_from_file_location("alpaca_proxy_watchdog", _MODULE_PATH)
    alpaca_proxy = importlib.util.module_from_spec(_SPEC)
    _SPEC.loader.exec_module(alpaca_proxy)


def _make_request(path: str, payload: dict, headers: dict[str, str] | None = None, source: str = "unknown"):
    body = json.dumps(payload).encode()

    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    raw_headers = [(b"content-type", b"application/json")]
    for k, v in (headers or {}).items():
        raw_headers.append((k.lower().encode(), v.encode()))

    scope = {
        "type": "http",
        "method": "POST",
        "path": path,
        "query_string": b"",
        "headers": raw_headers,
        "client": ("127.0.0.1", 12345),
    }
    req = Request(scope, receive)
    req.state.request_source = source
    return req


def _run(coro):
    return asyncio.run(coro)


@pytest.fixture(autouse=True)
def _clean_proxy_state(tmp_path, monkeypatch):
    alpaca_proxy.active_requests.clear()
    alpaca_proxy.queued_requests.clear()
    alpaca_proxy._slot_waiters.clear()
    alpaca_proxy._slot_capacity_cache.clear()
    alpaca_proxy._waiting_for_router_lock.clear()
    with alpaca_proxy._inflight_lock:
        alpaca_proxy._inflight_by_backend.clear()
    with alpaca_proxy.active_request_details_lock:
        alpaca_proxy.active_request_details.clear()
        alpaca_proxy.completed_requests.clear()
    # Fresh loop-bound primitives per test: asyncio.run() gives each test its own
    # loop, and a Condition/Lock bound to a closed loop raises on reuse.
    monkeypatch.setattr(alpaca_proxy, "active_requests_lock", asyncio.Condition())
    monkeypatch.setattr(alpaca_proxy, "vram_monitoring_lock", asyncio.Lock())
    monkeypatch.setattr(alpaca_proxy, "backend_swap_lock", asyncio.Lock())
    monkeypatch.setattr(alpaca_proxy, "_COMPLETED_REQUESTS_PATH", str(tmp_path / "completed.json"))
    monkeypatch.setattr(alpaca_proxy, "MODEL_ERRORS_FILE", str(tmp_path / "errors.jsonl"))
    monkeypatch.setattr(alpaca_proxy, "restart_llama_server", AsyncMock(return_value=True))
    monkeypatch.setattr(alpaca_proxy, "wait_for_llama_server_or_restart", AsyncMock(return_value=True))
    monkeypatch.setattr(alpaca_proxy, "restore_slot_cache", AsyncMock(return_value=True))
    monkeypatch.setattr(alpaca_proxy, "save_slot_cache", AsyncMock(return_value=True))
    monkeypatch.setattr(alpaca_proxy, "find_slot_for_request", AsyncMock(return_value=0))
    monkeypatch.setattr(alpaca_proxy, "apply_keep_alive_policy", AsyncMock())
    monkeypatch.setattr(alpaca_proxy, "record_metrics", AsyncMock())
    monkeypatch.setattr(alpaca_proxy, "mark_request_queued", AsyncMock(return_value=None))
    monkeypatch.setattr(alpaca_proxy, "activate_queued_request", AsyncMock())
    yield
    alpaca_proxy.active_requests.clear()
    alpaca_proxy.queued_requests.clear()
    alpaca_proxy._slot_waiters.clear()
    alpaca_proxy._slot_capacity_cache.clear()
    alpaca_proxy._waiting_for_router_lock.clear()
    with alpaca_proxy._inflight_lock:
        alpaca_proxy._inflight_by_backend.clear()
    with alpaca_proxy.active_request_details_lock:
        alpaca_proxy.active_request_details.clear()


def _mock_loaded_model(monkeypatch, backend: str) -> AsyncMock:
    monkeypatch.setattr(alpaca_proxy, "resolve_router_model", AsyncMock(return_value={"backend_model": backend}))
    ensure_mock = AsyncMock(return_value={"backend_model": backend})
    monkeypatch.setattr(alpaca_proxy, "ensure_model", ensure_mock)
    monkeypatch.setattr(alpaca_proxy, "router_model_state", AsyncMock(return_value="loaded"))
    monkeypatch.setattr(
        alpaca_proxy,
        "_fetch_model_slots",
        AsyncMock(return_value=[{"id": 0, "is_processing": False}]),
    )
    return ensure_mock


class _OkUpstream:
    """Upstream that answers /v1/chat/completions promptly with a valid payload."""

    def __init__(self):
        self.calls = 0

    async def post(self, url, json):
        self.calls += 1
        resp = MagicMock(status_code=200)
        resp.raise_for_status = MagicMock()
        resp.json.return_value = {
            "choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 291, "completion_tokens": 13},
        }
        return resp


class _HangingUpstream:
    """Upstream that accepts the POST and never answers (wedged engine)."""

    def __init__(self):
        self.calls = 0

    async def post(self, url, json):
        self.calls += 1
        await asyncio.sleep(60)
        return MagicMock(status_code=599)


class _HangingStreamCtx:
    def __init__(self, upstream):
        self._upstream = upstream
        self.status_code = 200

    async def __aenter__(self):
        self._upstream.calls += 1
        return self

    async def __aexit__(self, *exc):
        return False

    async def aiter_lines(self):
        await asyncio.sleep(60)
        yield ""


class _HangingStreamUpstream:
    def __init__(self):
        self.calls = 0

    def stream(self, method, url, json=None):
        return _HangingStreamCtx(self)


class _ChunkedStreamCtx:
    def __init__(self, lines):
        self._lines = lines
        self.status_code = 200

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def aiter_lines(self):
        for line in self._lines:
            await asyncio.sleep(0.001)
            yield line


class _ChunkedStreamUpstream:
    def __init__(self, lines):
        self._lines = lines
        self.calls = 0

    def stream(self, method, url, json=None):
        self.calls += 1
        return _ChunkedStreamCtx(self._lines)


def _guardian_body(**overrides):
    body = {
        "model": "qwen2.5-vl:7b",
        "messages": [{"role": "user", "content": "check the porch camera"}],
        "stream": False,
        "queue_timeout": 5.0,
    }
    body.update(overrides)
    return body


async def _drain(reps: int = 5):
    """Yield to the loop so background recovery tasks get scheduled before asserts."""
    for _ in range(reps):
        await asyncio.sleep(0.01)


def _reap_leftover_tasks():
    """Cancel and await tasks the legacy path leaves behind, excluding ourselves."""
    leftovers = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
    for t in leftovers:
        t.cancel()
    if leftovers:
        asyncio.gather(*leftovers, return_exceptions=True)


def test_v1_upstream_watchdog_fails_parked_request_with_retryable_503(monkeypatch):
    """A wedged engine must produce a retryable 503, release the slot, and trigger recovery."""

    async def _impl():
        backend = "qwen2.5-vl--7b"
        ensure_mock = _mock_loaded_model(monkeypatch, backend)
        monkeypatch.setattr(alpaca_proxy, "UPSTREAM_RESPONSE_TIMEOUT_S", 0.1)
        skip_swap = AsyncMock()
        monkeypatch.setattr(alpaca_proxy, "_ensure_model_skip_swap", skip_swap)

        upstream = _HangingUpstream()
        monkeypatch.setattr(alpaca_proxy, "client_httpx", upstream)

        req = _make_request("/v1/chat/completions", _guardian_body(), source="shared-llm/guardian")
        resp = await asyncio.wait_for(alpaca_proxy.openai_chat_completions(req), timeout=10)

        assert resp.status_code == 503
        assert resp.headers.get("Retry-After") == "5"
        payload = json.loads(resp.body)
        assert payload["error"]["code"] == "upstream_timeout"
        assert "first-response watchdog" in payload["error"]["message"]
        # Every attempt hit the watchdog and was retried through ensure_model before failing.
        # 5 = 3 attempt-level ensure_model calls + 2 watchdog retry recoveries.
        assert upstream.calls == 3
        assert ensure_mock.await_count == 5
        await _drain()
        skip_swap.assert_awaited_once()
        # The slot and the in-flight registration were released, so later requests can proceed.
        assert alpaca_proxy.active_requests.get(backend, 0) == 0
        assert not alpaca_proxy._inflight_by_backend.get(backend)
        assert alpaca_proxy.queued_requests.get(backend, 0) == 0
        # The park reason is visible in the completed-request audit trail.
        with alpaca_proxy.active_request_details_lock:
            assert alpaca_proxy.completed_requests
            assert any(
                "first-response watchdog" in str(entry.get("error", ""))
                for entry in alpaca_proxy.completed_requests
            )

    _run(_impl())


def test_v1_upstream_watchdog_does_not_fire_when_upstream_responds(monkeypatch, caplog):
    """Normal traffic passes through untouched and the send is now observable in the logs."""

    async def _impl():
        backend = "qwen2.5-vl--7b"
        _mock_loaded_model(monkeypatch, backend)
        monkeypatch.setattr(alpaca_proxy, "UPSTREAM_RESPONSE_TIMEOUT_S", 5.0)
        upstream = _OkUpstream()
        monkeypatch.setattr(alpaca_proxy, "client_httpx", upstream)

        req = _make_request("/v1/chat/completions", _guardian_body(), source="shared-llm/guardian")
        resp = await asyncio.wait_for(alpaca_proxy.openai_chat_completions(req), timeout=10)

        assert resp.status_code == 200
        payload = json.loads(resp.body)
        assert payload["choices"][0]["message"]["content"] == "ok"
        assert upstream.calls == 1
        assert alpaca_proxy.active_requests.get(backend, 0) == 0
        assert "[V1-CHAT] Sending payload to llama-server (attempt 0): model=qwen2.5-vl--7b, stream=False" in caplog.text

    with caplog.at_level("INFO", logger="alpaca-proxy"):
        _run(_impl())


def test_v1_disabled_watchdog_preserves_legacy_unbounded_wait(monkeypatch):
    """With the watchdog disabled the request waits (legacy behavior) instead of failing early."""

    async def _impl():
        backend = "qwen2.5-vl--7b"
        _mock_loaded_model(monkeypatch, backend)
        monkeypatch.setattr(alpaca_proxy, "UPSTREAM_RESPONSE_TIMEOUT_S", 0.0)
        upstream = _HangingUpstream()
        monkeypatch.setattr(alpaca_proxy, "client_httpx", upstream)

        req = _make_request("/v1/chat/completions", _guardian_body(), source="shared-llm/guardian")
        task = asyncio.create_task(alpaca_proxy.openai_chat_completions(req))
        await asyncio.sleep(0.3)
        assert not task.done(), "Disabled watchdog must not invent a timeout"
        assert upstream.calls == 1
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        # The legacy path leaves the upstream POST task running; reap it so the loop closes clean.
        _reap_leftover_tasks()

    _run(_impl())


def test_v1_stream_first_chunk_watchdog_yields_retryable_error(monkeypatch):
    """A stream that never emits a first chunk must end with a retryable SSE error, not park."""

    async def _impl():
        backend = "qwen2.5-vl--7b"
        _mock_loaded_model(monkeypatch, backend)
        monkeypatch.setattr(alpaca_proxy, "UPSTREAM_RESPONSE_TIMEOUT_S", 0.1)
        skip_swap = AsyncMock()
        monkeypatch.setattr(alpaca_proxy, "_ensure_model_skip_swap", skip_swap)

        upstream = _HangingStreamUpstream()
        monkeypatch.setattr(alpaca_proxy, "client_httpx", upstream)

        req = _make_request("/v1/chat/completions", _guardian_body(stream=True), source="shared-llm/guardian")
        resp = await asyncio.wait_for(alpaca_proxy.openai_chat_completions(req), timeout=10)
        assert resp.status_code == 200  # SSE envelope; the error arrives inside the stream
        chunks = []
        async for chunk in resp.body_iterator:
            chunks.append(chunk)
        text = "".join(chunks)
        assert "upstream_timeout" in text
        assert "first-response watchdog" in text
        assert upstream.calls == 3
        await _drain()
        skip_swap.assert_awaited_once()
        assert alpaca_proxy.active_requests.get(backend, 0) == 0

    _run(_impl())


def test_v1_stream_passes_chunks_after_first_watchdog_opener(monkeypatch):
    """After the first chunk the watchdog is out of the way: all chunks stream normally."""

    async def _impl():
        backend = "qwen2.5-vl--7b"
        _mock_loaded_model(monkeypatch, backend)
        monkeypatch.setattr(alpaca_proxy, "UPSTREAM_RESPONSE_TIMEOUT_S", 5.0)
        lines = [
            'data: {"choices": [{"delta": {"content": "he"}}]}',
            'data: {"choices": [{"delta": {"content": "llo"}}]}',
            "data: [DONE]",
        ]
        upstream = _ChunkedStreamUpstream(lines)
        monkeypatch.setattr(alpaca_proxy, "client_httpx", upstream)

        req = _make_request("/v1/chat/completions", _guardian_body(stream=True), source="shared-llm/guardian")
        resp = await asyncio.wait_for(alpaca_proxy.openai_chat_completions(req), timeout=10)
        chunks = []
        async for chunk in resp.body_iterator:
            chunks.append(chunk)
        text = "".join(chunks)
        for line in lines:
            assert line in text
        assert upstream.calls == 1
        assert "upstream_timeout" not in text
        assert alpaca_proxy.active_requests.get(backend, 0) == 0

    _run(_impl())


def test_v1_voice_preemption_still_beats_a_hanging_low_request(monkeypatch):
    """Voice preemption of an in-flight LOW request is untouched by the watchdog."""

    async def _impl():
        backend = "qwen2.5-vl--7b"
        _mock_loaded_model(monkeypatch, backend)
        monkeypatch.setattr(alpaca_proxy, "UPSTREAM_RESPONSE_TIMEOUT_S", 30.0)
        upstream = _HangingUpstream()
        monkeypatch.setattr(alpaca_proxy, "client_httpx", upstream)

        # Live Guardian requests arrive LOW via an explicit priority in the body;
        # preempt_low_requests only aborts LOW, so mirror that here.
        req = _make_request(
            "/v1/chat/completions",
            _guardian_body(priority="low"),
            source="shared-llm/guardian",
        )
        task = asyncio.create_task(alpaca_proxy.openai_chat_completions(req))
        for _ in range(100):
            await asyncio.sleep(0.02)
            if alpaca_proxy._inflight_by_backend.get(backend):
                break
        assert alpaca_proxy._inflight_by_backend.get(backend), "guardian request never reached in-flight"

        alpaca_proxy.preempt_low_requests(
            backend,
            for_request_id="voice1",
            for_source="voice/assistant",
            for_priority=alpaca_proxy.PRIORITY_HIGH,
        )
        resp = await asyncio.wait_for(task, timeout=5)
        assert resp.status_code == 503
        payload = json.loads(resp.body)
        assert payload["error"]["type"] == "preempted"
        assert alpaca_proxy.active_requests.get(backend, 0) == 0
        assert not alpaca_proxy._inflight_by_backend.get(backend)
        _reap_leftover_tasks()

    _run(_impl())


def test_wait_for_slot_entry_is_logged_for_real_traffic_but_not_keepers(monkeypatch, caplog):
    """Queued requests leave one [QUEUE] INFO line; prompt-keeper warmups stay silent."""

    async def _impl():
        backend = "kat--qlog"
        monkeypatch.setattr(alpaca_proxy, "router_model_state", AsyncMock(return_value="loaded"))
        monkeypatch.setattr(
            alpaca_proxy,
            "_fetch_model_slots",
            AsyncMock(return_value=[{"id": 0, "is_processing": False}]),
        )
        alpaca_proxy._slot_capacity_cache[backend] = 1

        ok = await asyncio.wait_for(
            alpaca_proxy.wait_for_slot(
                backend,
                timeout=5.0,
                model_name="kat:q",
                priority=alpaca_proxy.PRIORITY_LOW,
                request_id="r1",
                request_source="shared-llm/guardian",
            ),
            timeout=5,
        )
        assert ok is True
        assert f"[QUEUE] Waiting for slot on {backend}" in caplog.text
        assert "priority=LOW" in caplog.text
        assert "budget=5s" in caplog.text

        caplog.clear()
        ok2 = await asyncio.wait_for(
            alpaca_proxy.wait_for_slot(backend, timeout=5.0, is_prompt_keeper=True),
            timeout=5,
        )
        assert ok2 is True
        assert "[QUEUE]" not in caplog.text

    with caplog.at_level("INFO", logger="alpaca-proxy"):
        _run(_impl())
