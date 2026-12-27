"""A model stops as soon as the caller has gone, proven with real sockets on both sides."""

import asyncio
import importlib.util
import json
import os
import pathlib
import tempfile
import time
from unittest.mock import AsyncMock

import httpx
import pytest
import uvicorn

with tempfile.TemporaryDirectory() as _tmpdir:
    os.environ.setdefault("GRAMMAR_REGISTRY_DIR", os.path.join(_tmpdir, "grammars"))
    os.environ.setdefault("SCHEMA_REGISTRY_DIR", os.path.join(_tmpdir, "schemas"))
    _PATH = pathlib.Path(__file__).resolve().parent.parent / "alpaca-proxy.py"
    _SPEC = importlib.util.spec_from_file_location("alpaca_proxy_leaves", _PATH)
    proxy = importlib.util.module_from_spec(_SPEC)
    _SPEC.loader.exec_module(proxy)

pytestmark = pytest.mark.own_service  # both ends of every connection are started here

MODEL = "test-model"
CHAT = "/v1/chat/completions"
PATHS = [CHAT, "/v1/completions", "/api/chat", "/api/generate"]


class Engine:
    """A stand-in for llama-server that knows when its caller hung up."""

    def __init__(self, first_after: float | None, lines: int = 0, pause: float = 0.2):
        self.first_after, self.lines, self.pause = first_after, lines, pause
        self.asked, self.closed = asyncio.Event(), asyncio.Event()
        self.calls = 0

    async def __call__(self, reader, writer):
        head = await reader.readuntil(b"\r\n\r\n")
        size = next(int(row.split(b":")[1]) for row in head.lower().split(b"\r\n") if row.startswith(b"content-length"))
        await reader.readexactly(size)
        self.calls += 1
        self.asked.set()
        talk = asyncio.create_task(self.talk(writer))
        if await reader.read() == b"":
            self.closed.set()
        talk.cancel()
        writer.close()

    async def talk(self, writer):
        if self.first_after is None:
            return
        await asyncio.sleep(self.first_after)
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n")
        for n in range(self.lines):
            row = {"content": f"w{n} ", "choices": [{"index": 0, "text": f"w{n} ", "delta": {"content": f"w{n} "}, "finish_reason": None}]}
            writer.write(f"data: {json.dumps(row)}\n\n".encode())
            await writer.drain()
            await asyncio.sleep(self.pause)
        writer.write(b"data: [DONE]\n\n")
        await writer.drain()
        writer.close()


def scenario(monkeypatch, engine_args, act):
    async def run():
        engine = Engine(**engine_args)
        backend = await asyncio.start_server(engine, "127.0.0.1", 0)
        engine_url = f"http://127.0.0.1:{backend.sockets[0].getsockname()[1]}"
        for name, value in {
            "resolve_router_model": AsyncMock(return_value={"backend_model": MODEL}),
            "ensure_model": AsyncMock(return_value={"backend_model": MODEL}),
            "router_model_state": AsyncMock(return_value="loaded"),
            "_fetch_model_slots": AsyncMock(return_value=[{"id": 0, "is_processing": False}]),
            "engine_url_for_backend_model": lambda *_a, **_k: engine_url,
        }.items():
            monkeypatch.setattr(proxy, name, value)
        async with httpx.AsyncClient(timeout=30) as client:
            monkeypatch.setattr(proxy, "client_httpx", client)
            server = uvicorn.Server(
                uvicorn.Config(
                    proxy.app,
                    host="127.0.0.1",
                    port=0,
                    lifespan="off",
                    log_level="warning",
                    timeout_graceful_shutdown=1,
                )
            )
            serving = asyncio.create_task(server.serve())
            while not server.started:
                await asyncio.sleep(0.02)
            try:
                await asyncio.wait_for(act(engine, server.servers[0].sockets[0].getsockname()[1]), 25)
            finally:
                server.should_exit = True
                await serving
                backend.close()

    asyncio.run(run())


async def ask(port, path, stream):
    body = json.dumps(
        {"model": MODEL, "stream": stream, "prompt": "hi", "messages": [{"role": "user", "content": "hi"}]}
    ).encode()
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(
        f"POST {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n".encode()
        + body
    )
    await writer.drain()
    return reader, writer


async def released():
    until = time.monotonic() + 2
    while proxy.active_requests.get(MODEL, 0) and time.monotonic() < until:
        await asyncio.sleep(0.05)
    assert proxy.active_requests.get(MODEL, 0) == 0


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("path", PATHS)
def test_caller_leaves_before_the_first_word(monkeypatch, path, stream):
    async def act(engine, port):
        _, writer = await ask(port, path, stream)
        await asyncio.wait_for(engine.asked.wait(), 5)
        writer.close()
        await asyncio.wait_for(engine.closed.wait(), 2)
        await released()
        await asyncio.sleep(0.3)
        assert engine.calls == 1  # not asked again

    scenario(monkeypatch, {"first_after": None}, act)


@pytest.mark.parametrize("path", PATHS)
def test_caller_leaves_in_the_middle(monkeypatch, path):
    async def act(engine, port):
        reader, writer = await ask(port, path, True)
        while b"w1" not in await reader.readline():
            pass
        writer.close()
        await asyncio.wait_for(engine.closed.wait(), 2)
        await released()

    scenario(monkeypatch, {"first_after": 0, "lines": 100}, act)


@pytest.mark.parametrize("path", PATHS)
def test_slow_answer_with_pauses_arrives_complete(monkeypatch, path):
    async def act(engine, port):
        async with httpx.AsyncClient(timeout=20) as client:
            body = {"model": MODEL, "stream": True, "prompt": "hi", "messages": [{"role": "user", "content": "hi"}]}
            text = (await client.post(f"http://127.0.0.1:{port}{path}", json=body)).text
        assert all(f"w{n}" in text for n in range(4))
        await released()

    scenario(monkeypatch, {"first_after": 1, "lines": 4, "pause": 1}, act)


def test_a_full_context_may_be_read_to_the_end():
    """Reading 262,144 tokens at 400 a second takes 655 s, longer than the budget for a short question."""
    full = {"messages": [{"role": "user", "content": "word" * 262_144}]}
    assert proxy._first_answer_budget(full) > 1.5 * 262_144 / 400
    assert proxy._first_answer_budget(full) < float(proxy.LLAMA_SERVER_READ_TIMEOUT_SECONDS)
    assert proxy._first_answer_budget({"messages": [{"role": "user", "content": "hi"}]}) < 601
