import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from online_providers import (
    AGENT_HARNESS_SPECS,
    OnlineModelProvider,
    _query_harness_cli,
    build_agent_harness_cmd,
)
from web.shared_llm_benchmark import SharedLLMModelBenchmark


@pytest.mark.asyncio
@pytest.mark.parametrize("headers", [{"content-type": "text/event-stream"}, {}])
async def test_openrouter_accumulates_sse_deltas(headers):
    import httpx

    provider = OnlineModelProvider()
    provider.openrouter_api_key = "test-key"
    body = (
        'data: {"choices":[{"delta":{"content":"hello "}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"world"}}]}\n\n'
        'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
        "data: [DONE]\n\n"
    )
    response = httpx.Response(200, headers=headers, content=body)
    with patch("httpx.AsyncClient.post", new_callable=AsyncMock, return_value=response):
        result = await provider._query_online_model_impl("openrouter:test-model", "hi")
    assert result["success"] is True
    assert result["response"] == "hello world"
    assert result["finish_reason"] == "stop"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "embedded",
    [
        {"message": "Provider timed out after 301s", "code": 504, "metadata": {"error_type": "timeout"}},
        {"message": "Upstream unavailable", "code": 504, "status": "GATEWAY_TIMEOUT"},
        {"message": "Upstream unavailable", "metadata": {"error_type": "timeout"}},
    ],
)
async def test_openrouter_embedded_timeout_diagnosis_and_retry_cap(embedded):
    import httpx

    provider = OnlineModelProvider()
    provider.openrouter_api_key = "test-key"
    response = httpx.Response(200, json={"error": embedded})
    with (
        patch.object(provider, "_resolve_thinking_model", new_callable=AsyncMock, return_value=False),
        patch("httpx.AsyncClient.post", new_callable=AsyncMock, return_value=response) as post,
        patch("online_providers.asyncio.sleep", new_callable=AsyncMock) as sleep,
    ):
        result = await provider.query_online_model("openrouter:test-model", "hi")
    assert not result["success"]
    assert "HTTP 200 with embedded provider error" in result["error"]
    assert embedded["message"] in result["error"]
    if "code" in embedded:
        assert f"code={embedded['code']}" in result["error"]
    if "metadata" in embedded:
        assert "error_type=timeout" in result["error"]
    if "status" in embedded:
        assert "status=GATEWAY_TIMEOUT" in result["error"]
    assert "possible content filter" not in result["error"]
    assert post.await_count == 2
    sleep.assert_awaited_once()
    assert set(result) == {"success", "latency", "response", "thinking", "finish_reason", "tokens_generated", "error"}


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["code", "status"])
@pytest.mark.parametrize("as_string", [False, True])
@pytest.mark.parametrize("code, attempts", [(500, 5), (502, 5), (503, 5), (504, 2), (401, 1), (403, 1)])
async def test_embedded_http_error_retry_budget(field, as_string, code, attempts):
    import httpx

    provider = OnlineModelProvider()
    provider.openrouter_api_key = "test-key"
    embedded = {field: str(code) if as_string else code, "message": "Provider request failed"}
    response = httpx.Response(200, json={"error": embedded})
    with (
        patch.object(provider, "_resolve_thinking_model", new_callable=AsyncMock, return_value=False),
        patch("httpx.AsyncClient.post", new_callable=AsyncMock, return_value=response) as post,
        patch("online_providers.asyncio.sleep", new_callable=AsyncMock) as sleep,
    ):
        result = await provider.query_online_model("openrouter:test-model", "hi")
    assert result == {
        "success": False,
        "latency": result["latency"],
        "response": None,
        "thinking": None,
        "finish_reason": None,
        "tokens_generated": 0,
        "error": (
            "OpenRouter returned HTTP 200 with embedded provider error "
            f"(code={embedded.get('code')}, status={embedded.get('status')}, "
            "error_type=None: Provider request failed)"
        ),
    }
    assert post.await_count == attempts
    assert sleep.await_count == attempts - 1


@pytest.mark.parametrize("code", [401, 403])
def test_permanent_error_does_not_retry_transient_message(code):
    provider = OnlineModelProvider()
    error = provider._extract_online_content(
        {"error": {"code": code, "message": "timeout contacting upstream 503"}}, "OpenRouter"
    )[3]
    assert not provider._is_retryable_online_failure({"success": False, "error": error})


@pytest.mark.parametrize("code", [500, 502, 503, 504])
def test_retry_status_requires_explicit_code(code):
    assert OnlineModelProvider._is_retryable_online_failure({"success": False, "error": f"OpenRouter HTTP {code}"})
    assert not OnlineModelProvider._is_retryable_online_failure(
        {"success": False, "error": f"Invalid request: identifier {code}"}
    )


def test_online_content_embedded_error_precedes_choices():
    provider = OnlineModelProvider()
    content, thinking, finish, error = provider._extract_online_content(
        {"error": {"code": 504, "message": "Provider timeout"}, "choices": [{"message": {"content": "partial"}}]},
        "OpenRouter",
    )
    assert content is thinking is finish is None
    assert "code=504" in error
    assert "embedded provider error" in error
    assert "no choices" in provider._extract_online_content({}, "OpenRouter")[3]


@pytest.mark.asyncio
@pytest.mark.parametrize("error", ["OpenRouter HTTP 429", "Online request failed: network timeout"])
async def test_online_rate_limit_and_network_retry_budget_unchanged(error):
    provider = OnlineModelProvider()
    failure = {"success": False, "latency": 1, "response": None, "tokens_generated": 0, "error": error}
    with (
        patch.object(provider, "_resolve_thinking_model", new_callable=AsyncMock, return_value=False),
        patch.object(provider, "_query_online_model_impl", new_callable=AsyncMock, return_value=failure) as query,
        patch("online_providers.asyncio.sleep", new_callable=AsyncMock) as sleep,
    ):
        result = await provider.query_online_model("openrouter:test-model", "hi")
    assert not result["success"]
    assert query.await_count == 5
    assert sleep.await_count == 4


@pytest.mark.asyncio
@pytest.mark.parametrize("exhausted_thinking", [False, True])
async def test_online_latency_includes_retries_backoff_and_continuation(exhausted_thinking):
    import time
    from types import SimpleNamespace

    provider = OnlineModelProvider()
    clock = [100.0]
    attempts = iter(
        [
            {"success": False, "response": None, "finish_reason": None, "error": "HTTP 429"},
            {
                "success": not exhausted_thinking,
                "response": None if exhausted_thinking else "part",
                "finish_reason": "length",
                "error": "empty response" if exhausted_thinking else None,
            },
            {"success": True, "response": "done", "finish_reason": "stop", "error": None},
        ]
    )

    async def query(*args, **kwargs):
        clock[0] += 10
        return {"latency": 10, "thinking": "reasoning", "tokens_generated": 5, **next(attempts)}

    async def sleep(delay):
        clock[0] += delay

    with (
        patch("online_providers.time", SimpleNamespace(time=time.time, monotonic=lambda: clock[0])),
        patch.object(provider, "_resolve_thinking_model", new_callable=AsyncMock, return_value=True),
        patch.object(provider, "_query_online_model_impl", side_effect=query) as impl,
        patch("online_providers.asyncio.sleep", side_effect=sleep),
    ):
        result = await provider.query_online_model("openrouter:test-model", "hi")
    assert result["success"]
    assert result["response"].endswith("done")
    assert result["latency"] == 35.5
    assert result["latency"] > 10
    assert impl.await_count == 3


def test_online_decode_preserves_json_and_malformed_body():
    import httpx

    data, error = OnlineModelProvider._decode_json_response(httpx.Response(200, json={"choices": []}), "OpenRouter")
    assert data == {"choices": []}
    assert error is None
    data, error = OnlineModelProvider._decode_json_response(httpx.Response(200, text="Not Found"), "OpenRouter")
    assert data is None
    assert not error["success"]
    assert "non-JSON body" in error["error"]


def test_online_decode_unwraps_nested_completion_envelope():
    import httpx

    # ClinePass nests the completion under "data": {"choices": [...]}.
    enveloped = {"data": {"choices": [{"message": {"content": "PONG"}}]}, "success": True}
    data, error = OnlineModelProvider._decode_json_response(httpx.Response(200, json=enveloped), "Cline API")
    assert error is None
    assert data == {"choices": [{"message": {"content": "PONG"}}]}
    # A "data" key that is not a completion envelope (e.g. a models list) is left alone.
    models = {"data": [{"id": "a"}]}
    data, error = OnlineModelProvider._decode_json_response(httpx.Response(200, json=models), "Cline API")
    assert data == {"data": [{"id": "a"}]}


@pytest.mark.parametrize("measured", [False, True])
def test_online_tracker_marks_estimates_and_unknown_ttft(monkeypatch, measured):
    from collections import deque

    import online_providers as online

    monkeypatch.setattr(online, "_active_online_requests", {})
    monkeypatch.setattr(online, "_completed_online_requests", deque(maxlen=50))
    online.start_online_request("tracker-test", "openrouter:test", "openrouter", {"prompt": "x" * 4000})
    online.complete_online_request(
        "tracker-test",
        {"success": True, "response": "a response", "tokens_generated": 0, "error": None},
        prompt_tokens=1000 if measured else 0,
        completion_tokens=10 if measured else 0,
    )
    tracked = online.get_online_requests()
    assert tracked["active_requests"] == []
    record = tracked["completed_requests"][0]
    assert record["ttft_seconds"] is None
    assert record["prompt_tokens_estimated"] is not measured
    assert record["completion_tokens_estimated"] is not measured
    assert record["prompt_tokens"] == (1000 if measured else 500)
    assert record["completion_tokens"] == (10 if measured else 2)
    assert record["duration_seconds"] >= 0


def test_online_model_provider_detection():
    provider = OnlineModelProvider()
    assert provider.is_online_model("openrouter:google/gemini-2.0-flash-exp:free") is True
    assert provider.is_online_model("huggingface:meta-llama/Llama-3.1-8B-Instruct") is True
    assert provider.is_online_model("cloudflare:@cf/meta/llama-3.1-8b-instruct") is True
    assert provider.is_online_model("opencode_zen:zen-coder-v1") is True
    assert provider.is_online_model("groq:llama-3.3-70b-versatile") is True
    assert provider.is_online_model("orcarouter:openai/gpt-4o-mini") is True
    assert provider.is_online_model("gemini:gemini-2.5-flash") is True
    assert provider.is_online_model("opencode:opencode/mimo-v2.6-flash-free") is True
    assert provider.is_online_model("qwen2.5-coder:7b") is False


@pytest.mark.asyncio
async def test_shared_benchmark_online_query_bypasses_local_slot_path(monkeypatch):
    import web.shared_llm_benchmark as benchmark_module

    bench = SharedLLMModelBenchmark()
    online_query = AsyncMock(
        return_value={
            "success": True,
            "latency": 0.01,
            "response": "online",
            "tokens_generated": 1,
            "error": None,
        }
    )
    monkeypatch.setattr(benchmark_module.online_model_provider, "is_online_model", lambda model: True)
    monkeypatch.setattr(benchmark_module.online_model_provider, "query_online_model", online_query)
    monkeypatch.setattr(
        benchmark_module.context_awareness,
        "resolve_context_window",
        AsyncMock(side_effect=AssertionError("local context path was entered")),
    )

    result = await bench.query_model("openrouter:test/model", use_proxy=True, prompt="hello")

    assert result["success"] is True
    online_query.assert_awaited_once()
    assert online_query.await_args.kwargs["model_identifier"] == "openrouter:test/model"


def test_online_model_provider_parse():
    provider = OnlineModelProvider()
    p, m = provider.parse_model_identifier("openrouter:meta-llama/llama-3.3-70b-instruct:free")
    assert p == "openrouter"
    assert m == "meta-llama/llama-3.3-70b-instruct:free"

    p, m = provider.parse_model_identifier("hf:meta-llama/Llama-3.1-8B-Instruct")
    assert p == "huggingface"
    assert m == "meta-llama/Llama-3.1-8B-Instruct"

    p, m = provider.parse_model_identifier("llama3:latest")
    assert p == "local"
    assert m == "llama3:latest"

    p, m = provider.parse_model_identifier("groq:llama-3.3-70b-versatile")
    assert p == "groq"
    assert m == "llama-3.3-70b-versatile"

    p, m = provider.parse_model_identifier("orcarouter:openai/gpt-4o-mini")
    assert p == "orcarouter"
    assert m == "openai/gpt-4o-mini"

    p, m = provider.parse_model_identifier("gemini:gemini-2.5-flash")
    assert p == "gemini"
    assert m == "gemini-2.5-flash"

    p, m = provider.parse_model_identifier("opencode:opencode/mimo-v2.6-flash-free")
    assert p == "opencode"
    assert m == "opencode/mimo-v2.6-flash-free"


@pytest.mark.asyncio
async def test_online_model_query_opencode_cli_mock():
    provider = OnlineModelProvider()

    # Simulate `opencode run --format json` NDJSON stdout.
    stdout = (
        b'{"type":"text","part":{"text":"BENCH_OK"}}\n'
        b'{"type":"step_finish","part":{"reason":"stop","tokens":{"output":5}}}\n'
    )

    mock_proc = MagicMock()
    mock_proc.returncode = 0
    mock_proc.communicate = AsyncMock(return_value=(stdout, b""))
    mock_proc.kill = MagicMock()
    mock_proc.wait = AsyncMock(return_value=0)

    with (
        patch("shutil.which", return_value="/usr/local/bin/opencode"),
        patch("asyncio.create_subprocess_exec", new_callable=AsyncMock, return_value=mock_proc) as exec_mock,
    ):
        res = await provider.query_online_model(
            "opencode:opencode/mimo-v2.6-flash-free",
            prompt="Reply with exactly: BENCH_OK",
        )
        assert res["success"] is True
        assert res["response"] == "BENCH_OK"
        assert res["tokens_generated"] == 5
        assert res["finish_reason"] == "stop"
        argv = exec_mock.await_args[0]
        assert argv[argv.index("-m") + 1] == "opencode/mimo-v2.6-flash-free"


@pytest.mark.asyncio
async def test_online_model_query_opencode_cli_missing_binary():
    provider = OnlineModelProvider()
    with patch("shutil.which", return_value=None):
        res = await provider.query_online_model(
            "opencode:opencode/mimo-v2.6-flash-free",
            prompt="hi",
        )
    assert res["success"] is False
    assert "opencode CLI" in res.get("error", "")


@pytest.mark.asyncio
async def test_zen_free_tier_403_falls_back_to_opencode_cli():
    """Zen's free tier 403s raw HTTP; the provider must retry via `opencode run`."""
    provider = OnlineModelProvider()
    provider.opencode_zen_base_url = "https://opencode.ai/zen/v1"

    mock_resp = MagicMock()
    mock_resp.status_code = 403
    mock_resp.text = (
        '{"error":{"message":"OpenCode\'s free tier can only be used from within OpenCode"}}'
    )
    mock_resp.json.return_value = {
        "error": {"message": "OpenCode's free tier can only be used from within OpenCode"}
    }

    stdout = (
        b'{"type":"text","part":{"text":"FALLBACK_OK"}}\n'
        b'{"type":"step_finish","part":{"reason":"stop","tokens":{"output":3}}}\n'
    )
    mock_proc = MagicMock()
    mock_proc.returncode = 0
    mock_proc.communicate = AsyncMock(return_value=(stdout, b""))
    mock_proc.kill = MagicMock()
    mock_proc.wait = AsyncMock(return_value=0)

    with (
        patch("httpx.AsyncClient.post", new_callable=AsyncMock, return_value=mock_resp),
        patch("shutil.which", return_value="/usr/local/bin/opencode"),
        patch("asyncio.create_subprocess_exec", new_callable=AsyncMock, return_value=mock_proc) as exec_mock,
    ):
        res = await provider.query_online_model(
            "opencode_zen:mimo-v2.6-flash-free",
            prompt="hi",
        )

    assert res["success"] is True
    assert res["response"] == "FALLBACK_OK"
    assert mock_proc.communicate.called
    # Bare Zen ids must be namespace-qualified or `opencode run -m` 500s.
    argv = exec_mock.await_args[0]
    assert argv[argv.index("-m") + 1] == "opencode/mimo-v2.6-flash-free"


@pytest.mark.asyncio
async def test_online_model_query_openrouter_mock():
    provider = OnlineModelProvider()
    provider.openrouter_api_key = "test-key"

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "choices": [{"message": {"content": "light_on"}}],
        "usage": {"completion_tokens": 5},
    }

    with patch("httpx.AsyncClient.post", new_callable=AsyncMock, return_value=mock_resp):
        res = await provider.query_online_model(
            "openrouter:google/gemini-2.0-flash-exp:free",
            prompt="Classify intent",
        )
        assert res["success"] is True
        assert res["response"] == "light_on"
        assert res["tokens_generated"] == 5


@pytest.mark.asyncio
async def test_online_model_query_groq_mock():
    provider = OnlineModelProvider()
    provider.groq_api_key = "test-key"

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "choices": [{"message": {"content": "42"}}],
        "usage": {"completion_tokens": 3},
    }

    with patch("httpx.AsyncClient.post", new_callable=AsyncMock, return_value=mock_resp):
        res = await provider.query_online_model(
            "groq:llama-3.3-70b-versatile",
            prompt="What is the answer?",
        )
        assert res["success"] is True
        assert res["response"] == "42"
        assert res["tokens_generated"] == 3


@pytest.mark.asyncio
async def test_online_model_query_groq_no_key():
    provider = OnlineModelProvider()
    provider.groq_api_key = ""

    res = await provider.query_online_model("groq:llama-3.3-70b-versatile", prompt="hi")
    assert res["success"] is False
    assert "GROQ_API_KEY" in res.get("error", "")


@pytest.mark.asyncio
async def test_online_model_query_orcarouter_mock():
    provider = OnlineModelProvider()
    provider.orcarouter_api_key = "test-key"

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "choices": [{"message": {"content": "42"}}],
        "usage": {"completion_tokens": 3},
    }

    with patch("httpx.AsyncClient.post", new_callable=AsyncMock, return_value=mock_resp):
        res = await provider.query_online_model(
            "orcarouter:openai/gpt-4o-mini",
            prompt="What is the answer?",
        )
        assert res["success"] is True
        assert res["response"] == "42"
        assert res["tokens_generated"] == 3


@pytest.mark.asyncio
async def test_online_headroom_uses_run_budget_floor():
    """Headroom math uses caller-supplied UI values only: max(2*est, budget, base//2)."""
    provider = OnlineModelProvider()

    async def fake_impl(model_id, prompt, max_tokens, *args, **kwargs):
        return {
            "success": True,
            "latency": 0.1,
            "response": "done",
            "thinking": None,
            "finish_reason": "stop",
            "tokens_generated": 5,
            "error": None,
        }

    captured = {}

    async def spy_impl(model_id, prompt, max_tokens, *args, **kwargs):
        captured["max_tokens"] = max_tokens
        return await fake_impl(model_id, prompt, max_tokens, *args, **kwargs)

    with (
        patch.object(provider, "_query_online_model_impl", side_effect=spy_impl),
        patch.object(provider, "_resolve_thinking_model", new_callable=AsyncMock, return_value=True),
    ):
        # base 8000, estimate 0, run budget 2048 -> headroom max(0, 2048, 4000) = 4000
        res = await provider.query_online_model(
            "openrouter:deepseek/deepseek-r1", prompt="hi", max_tokens=8000, reasoning_budget=2048
        )
        assert res["success"] is True
        assert captured["max_tokens"] == 8000 + 4000

        # base 8000, estimate 4096, budget 1024 -> headroom max(8192, 1024, 4000) = 8192
        res = await provider.query_online_model(
            "openrouter:deepseek/deepseek-r1",
            prompt="hi",
            max_tokens=8000,
            reasoning_estimate=4096,
            reasoning_budget=1024,
        )
        assert res["success"] is True
        assert captured["max_tokens"] == 8000 + 8192

        # no UI values at all -> headroom max(0, 0, 4000) = base//2, no literals
        res = await provider.query_online_model("openrouter:deepseek/deepseek-r1", prompt="hi", max_tokens=8000)
        assert res["success"] is True
        assert captured["max_tokens"] == 8000 + 4000


@pytest.mark.asyncio
async def test_online_model_query_orcarouter_no_key():
    provider = OnlineModelProvider()
    provider.orcarouter_api_key = ""

    res = await provider.query_online_model("orcarouter:openai/gpt-4o-mini", prompt="hi")
    assert res["success"] is False
    assert "ORCAROUTER_API_KEY" in res.get("error", "")


@pytest.mark.asyncio
async def test_orcarouter_test_connection_mock():
    provider = OnlineModelProvider()

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {"data": [{"id": "openai/gpt-4o-mini"}, {"id": "deepseek/deepseek-chat"}]}

    with patch("httpx.AsyncClient.get", new_callable=AsyncMock, return_value=mock_resp):
        res = await provider.test_connection("orcarouter", {"orcarouter_api_key": "test-key"})
        assert res["success"] is True
        assert "2 models" in res.get("message", "")


@pytest.mark.asyncio
async def test_orcarouter_test_connection_no_key():
    provider = OnlineModelProvider()
    provider.orcarouter_api_key = ""

    res = await provider.test_connection("orcarouter", {})
    assert res["success"] is False
    assert "not provided" in res.get("error", "")


@pytest.mark.asyncio
async def test_orcarouter_fetch_live_models_mock():
    provider = OnlineModelProvider()
    provider.orcarouter_api_key = "test-key"

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "data": [
            {"id": "openai/gpt-4o-mini", "owned_by": "openai"},
            {"id": "deepseek/deepseek-chat", "owned_by": "deepseek"},
        ]
    }

    with patch("httpx.AsyncClient.get", new_callable=AsyncMock, return_value=mock_resp):
        results = await provider.fetch_live_models(provider="orcarouter")
        ids = [r["id"] for r in results]
        assert "orcarouter:openai/gpt-4o-mini" in ids
        assert "orcarouter:deepseek/deepseek-chat" in ids
        assert all(r["provider"] == "orcarouter" for r in results)


@pytest.mark.asyncio
async def test_online_model_query_gemini_mock():
    provider = OnlineModelProvider()
    provider.gemini_api_key = "test-key"

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "candidates": [
            {
                "content": {"parts": [{"text": "light_on"}], "role": "model"},
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {"candidatesTokenCount": 5},
    }

    with patch("httpx.AsyncClient.post", new_callable=AsyncMock, return_value=mock_resp):
        res = await provider.query_online_model(
            "gemini:gemini-2.5-flash",
            prompt="Classify intent",
        )
        assert res["success"] is True
        assert res["response"] == "light_on"
        assert res["tokens_generated"] == 5


@pytest.mark.asyncio
async def test_online_model_query_gemini_empty():
    provider = OnlineModelProvider()
    provider.gemini_api_key = "test-key"

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "candidates": [{"content": {"parts": [], "role": "model"}, "finishReason": "MAX_TOKENS"}],
        "usageMetadata": {"candidatesTokenCount": 0},
    }

    with patch("httpx.AsyncClient.post", new_callable=AsyncMock, return_value=mock_resp):
        res = await provider.query_online_model(
            "gemini:gemini-2.5-flash",
            prompt="Say hi",
            max_retries=0,
        )
        assert res["success"] is False
        assert "empty response" in res.get("error", "").lower()


@pytest.mark.asyncio
async def test_online_model_query_gemini_no_key():
    provider = OnlineModelProvider()
    provider.gemini_api_key = ""

    res = await provider.query_online_model("gemini:gemini-2.5-flash", prompt="hi")
    assert res["success"] is False
    assert "GEMINI_API_KEY" in res.get("error", "")


@pytest.mark.asyncio
async def test_online_model_query_gemini_429_rate_limit():
    provider = OnlineModelProvider()
    provider.gemini_api_key = "test-key"

    mock_resp = MagicMock()
    mock_resp.status_code = 429
    mock_resp.json.return_value = {
        "error": {
            "message": "You exceeded your current quota, please check your plan and billing details.",
            "status": "RESOURCE_EXHAUSTED",
        }
    }

    with patch("httpx.AsyncClient.post", new_callable=AsyncMock, return_value=mock_resp):
        res = await provider.query_online_model(
            "gemini:gemini-3.7-flash",
            prompt="Say hi",
            max_retries=0,
        )
        assert res["success"] is False
        err = res.get("error", "")
        assert "rate limit exceeded" in err.lower()
        assert "service usage" in err.lower()
        assert "429" in err
        assert "You exceeded your current quota" not in err


@pytest.mark.asyncio
async def test_shared_llm_benchmark_tasks_and_validation():
    bench = SharedLLMModelBenchmark()
    tasks = bench.get_all_tasks()
    assert len(tasks) >= 10

    # Test code validation
    valid_redis_code = """
class MultiTenantLock:
    def __init__(self, redis_client, user_id, resource_id):
        self.redis = redis_client
        self.key = f"lock:{user_id}:{resource_id}"
    def acquire(self, timeout=10):
        return True
    def release(self):
        return True
"""
    val = bench.validate_code(valid_redis_code, task_type="redis_lock")
    assert val["valid_syntax"] is True
    assert val["is_complete"] is True

    # Test JSON validation
    valid_json = '```json\n{"tool": "nextcloud_list_files", "args": {"directory": "/documents"}}\n```'
    j_val = bench.validate_json_payload(valid_json, required_keys=["tool", "args"])
    assert j_val["valid_json"] is True
    assert j_val["is_complete"] is True


def test_shared_llm_strip_thinking_handles_prose_blocks():
    bench = SharedLLMModelBenchmark()
    # XML-style thinking block.
    assert (
        bench.strip_thinking("Let me think<thinking>carefully</thinking> answer is 42") == "Let me think answer is 42"
    )
    # Prose thinking marker used by reasoning models.
    text = " thinking step by step about the request we need to classify response light_on"
    assert bench.strip_thinking(text) == "light_on"
    assert "thinking" not in bench.strip_thinking(text)


def test_shared_llm_strip_thinking_keeps_prose_that_merely_says_thinking():
    """The prose marker must not delete an answer that uses the words as English.

    Regression: the unanchored " thinking.*? response" pattern matched two
    ordinary words anywhere in a response and deleted the span between them.
    On a correct logic_knights answer it reduced the conclusion to
    "A is is that A is a knight.", and when "response" fell near the end it
    left only whitespace -- stored as response='\\n', scored 0 on a right answer.
    """
    bench = SharedLLMModelBenchmark()

    # The real failing shape: "thinking" and "response" both appear mid-answer.
    answer = (
        "## Solution\n\n"
        "A is thinking about what to say. Each case:\n\n"
        "1. A knight, B knave -> consistent.\n"
        "2. A knave, B knight -> inconsistent.\n\n"
        "The final response is that A is a knight."
    )
    assert bench.strip_thinking(answer) == answer

    # A correct answer must survive verbatim, not just "mostly survive".
    knights = "A is thinking about the knight puzzle. **A is a knight, and B is a knave.**"
    assert bench.strip_thinking(knights) == knights

    # Whitespace-only residue was the observable symptom: never return just "\n".
    trailing = "Let me work through the response very carefully indeed"
    assert bench.strip_thinking(trailing).strip() != ""

    # Anchored behaviour is unchanged for the gateway's leading-preamble shape,
    # and now works regardless of capitalisation.
    preamble = " Thinking step by step about the request response light_on"
    assert bench.strip_thinking(preamble) == "light_on"


def test_shared_llm_clean_json_block_brace_depth():
    bench = SharedLLMModelBenchmark()
    # Trailing prose after the JSON payload must NOT be swallowed by a greedy regex.
    text = 'The answer is {"tool": "lightcontrolrequest", "args": {"entity_id": "light.living_room"}} hope that helps'
    cleaned = bench.clean_json_block(text)
    import json as _json

    parsed = _json.loads(cleaned)
    assert parsed["tool"] == "lightcontrolrequest"
    # Nested braces inside a JSON string value stay balanced.
    nested = '{"note": "like {really} nested", "tool": "contextsearchrequest"}'
    parsed_nested = _json.loads(bench.clean_json_block(nested))
    assert parsed_nested["tool"] == "contextsearchrequest"


def test_shared_llm_json_control_char_repair():
    bench = SharedLLMModelBenchmark()
    # Raw newline inside a JSON string value (common model artifact).
    text = '{"tool": "lightcontrolrequest", "args": {"entity_id": "light\nliving_room"}}'
    val = bench.validate_json_payload(text)
    assert val["valid_json"] is True
    assert val["parsed"]["args"]["entity_id"] == "light\nliving_room"


def test_shared_llm_tool_resolution():
    from web.shared_llm_benchmark import _resolve_tool_name

    # Exact canonical match.
    assert _resolve_tool_name("lightcontrolrequest") == "lightcontrolrequest"
    # Regex alias tier (mirrors downstream app resolution).
    assert _resolve_tool_name("light_control") == "lightcontrolrequest"
    assert _resolve_tool_name("media play request") == "mediaplayrequest"
    assert _resolve_tool_name("context search") == "contextsearchrequest"
    # Fuzzy tier.
    assert _resolve_tool_name("lightcntrolreq") == "lightcontrolrequest"
    # Unresolvable returns empty.
    assert _resolve_tool_name("") == ""
    assert _resolve_tool_name("zzzz_nonsense") == ""
    # Home-Assistant domain__Service names are never canonical request tools:
    # neither the regex tier ("play" inside "player") nor the fuzzy tier may
    # resolve them, matching the gateway's Unknown-tool rejection.
    assert _resolve_tool_name("media_player__HassSetVolume") == ""
    assert _resolve_tool_name("light__HassTurnOn") == ""


def test_shared_llm_tool_request_tasks_and_validation():
    bench = SharedLLMModelBenchmark()
    tool_tasks = [t for t in bench.get_all_tasks() if t["task_type"] == "tool_request"]
    assert len(tool_tasks) >= 4
    ids = {t["id"] for t in tool_tasks}
    assert {
        "tool_request_light_control",
        "tool_request_media_play",
        "tool_request_rag_search",
        "tool_request_git_commit",
    } <= ids

    # Valid canonical tool call passes.
    valid = '{"tool": "lightcontrolrequest", "args": {"entity_id": "light.living_room", "brightness_pct": 80}}'
    val = bench.validate_json_payload(valid)
    assert val["valid_json"] is True

    # A hallucinated/alias name that resolves to the wrong tool must fail.
    wrong = '{"tool": "mediaplayrequest", "args": {"player": "kitchen", "media_id": "x"}}'
    val_wrong = bench.validate_json_payload(wrong)
    assert val_wrong["valid_json"] is True  # parses fine, resolution check rejects it


def test_shared_llm_v3_tool_resolution():
    from web.shared_llm_benchmark import _CANONICAL_TOOLS, _resolve_tool_name

    v3_tools = {
        "delegateravenrequest",
        "delegateworkspacerequest",
        "delegatelookuprequest",
        "delegatesubagentrequest",
        "delegatenotifyrequest",
        "missionobjectivesrequest",
        "missioncompleterequest",
        "locationrequest",
        "dropinrequest",
        "workspacelistrequest",
        "gardensummary",
        "gardenlogcare",
        "gardenlogharvest",
        "gardenplansuggest",
        "gardenpreservationguide",
        "gardenrecipematches",
    }
    assert v3_tools <= _CANONICAL_TOOLS
    for tool in v3_tools:
        assert _resolve_tool_name(tool) == tool

    # Exact canonical matching strips spacing/underscores and ignores case, so
    # the PascalCase and snake_case names a model actually emits resolve.
    assert _resolve_tool_name("DelegateRavenRequest") == "delegateravenrequest"
    assert _resolve_tool_name("BibleRequest") == "biblerequest"
    assert _resolve_tool_name("garden_summary") == "gardensummary"
    assert _resolve_tool_name("MissionCompleteRequest") == "missioncompleterequest"
    assert _resolve_tool_name("WorkspaceListRequest") == "workspacelistrequest"

    # Tier-2 aliases for the v3 delegation, mission and household surfaces.
    assert _resolve_tool_name("delegate to raven") == "delegateravenrequest"
    assert _resolve_tool_name("delegate workspace") == "delegateworkspacerequest"
    assert _resolve_tool_name("mission complete") == "missioncompleterequest"
    assert _resolve_tool_name("garden summary") == "gardensummary"
    assert _resolve_tool_name("workspace list") == "workspacelistrequest"

    # Home-Assistant domain__Service names remain unresolvable.
    assert _resolve_tool_name("calendar__CalendarRead") == ""
    assert _resolve_tool_name("media_player__HassSetVolume") == ""


def test_shared_llm_v3_tool_request_grader_shapes():
    bench = SharedLLMModelBenchmark()

    workspace_task = {
        "required_tool": "delegateworkspacerequest",
        "required_args": ["workspace_id", "prompt"],
        "expected_arg_values": {"workspace_id": ["homelab"]},
    }
    nested = '{"tool": "DelegateWorkspaceRequest", "args": {"workspace_id": "Homelab", "prompt": "add healthcheck"}}'
    nested_res = bench.grade_tool_request(nested, workspace_task)
    assert nested_res["is_complete"] is True
    assert nested_res["resolved_tool"] == "delegateworkspacerequest"
    assert nested_res["arg_values_match"] is True

    wrong_workspace = '{"tool": "DelegateWorkspaceRequest", "args": {"workspace_id": "default", "prompt": "x"}}'
    assert bench.grade_tool_request(wrong_workspace, workspace_task)["is_complete"] is False

    calendar_task = {
        "required_tool": "calendarrequest",
        "required_args": ["action"],
        "expected_arg_values": {"action": ["read", "list", "get"]},
    }
    flat = '{"tool": "CalendarRequest", "action": "read", "start_date": "2026-11-29"}'
    flat_res = bench.grade_tool_request(flat, calendar_task)
    assert flat_res["is_complete"] is True
    assert flat_res["args_match"] is True

    # A flat call may use action as the tool name, with the real action in
    # sub_action (the gateway's tolerance for that shape).
    sub_action = '{"action": "CalendarRequest", "sub_action": "read"}'
    assert bench.grade_tool_request(sub_action, calendar_task)["is_complete"] is True

    allowed_task = {
        "required_tool": "workspaceshellrequest",
        "allowed_tools": ["workspaceshellrequest", "workspacelintrequest"],
        "required_args": [],
    }
    lint = '{"tool": "WorkspaceLintRequest", "args": {"path": "services/gateway/app.py"}}'
    assert bench.grade_tool_request(lint, allowed_task)["is_complete"] is True
    complete = '{"tool": "MissionCompleteRequest", "args": {}}'
    assert bench.grade_tool_request(complete, allowed_task)["is_complete"] is False


def test_shared_llm_v3_direct_no_tool_grader():
    bench = SharedLLMModelBenchmark()
    task = {"required_substrings": [["shepherd"], ["psalm 23"]], "max_chars": 300}

    good = "The LORD is the shepherd, as Psalm 23 says. [Book: NKJV, Psalm 23]"
    good_res = bench.grade_direct_no_tool(good, task)
    assert good_res["is_complete"] is True
    assert good_res["no_tool_call"] is True

    tool_call = '{"tool": "ContextSearchRequest", "args": {"query": "Psalm 23 shepherd"}}'
    assert bench.grade_direct_no_tool(tool_call, task)["is_complete"] is False

    missing_phrase = "Psalm 23 says the LORD leads his people."
    assert bench.grade_direct_no_tool(missing_phrase, task)["is_complete"] is False

    too_long = "shepherd psalm 23 " + ("x" * 400)
    assert bench.grade_direct_no_tool(too_long, task)["is_complete"] is False

    forbidden = {"required_substrings": ["key"], "forbidden_substrings": ["DelegateRavenRequest"]}
    text = "Call DelegateRavenRequest; the key is missing."
    assert bench.grade_direct_no_tool(text, forbidden)["is_complete"] is False


def test_shared_llm_v3_search_replace_patch_grader():
    bench = SharedLLMModelBenchmark()
    original = (
        "def get_page(items, page, page_size):\n"
        "    start = (page - 1) * page_size\n"
        "    end = start + page_size - 1\n"
        "    return items[start:end]"
    )
    task = {
        "original_code": original,
        "verify_expr": (
            "get_page(list(range(10)), 1, 3) == [0, 1, 2] "
            "and get_page(list(range(10)), 2, 3) == [3, 4, 5]"
        ),
        "expected_in_patched": ["    end = start + page_size\n"],
        "forbidden_in_patched": ["page_size - 1"],
    }
    good = (
        "<<<SEARCH\n"
        "    end = start + page_size - 1\n"
        "===\n"
        "    end = start + page_size\n"
        ">>>REPLACE"
    )
    good_res = bench.grade_search_replace_patch(good, task)
    assert good_res["is_complete"] is True
    assert good_res["block_found"] is True
    assert good_res["syntax_valid"] is True
    assert good_res["verify_passed"] is True

    # A unified diff is not SharedLLM's surgical patch format.
    unified = (
        "--- a/utils.py\n+++ b/utils.py\n@@\n"
        "-    end = start + page_size - 1\n"
        "+    end = start + page_size"
    )
    assert bench.grade_search_replace_patch(unified, task)["is_complete"] is False

    # The search text must occur verbatim in the original.
    bad_search = (
        "<<<SEARCH\n"
        "    end = start + page_size - 2\n"
        "===\n"
        "    end = start + page_size\n"
        ">>>REPLACE"
    )
    assert bench.grade_search_replace_patch(bad_search, task)["is_complete"] is False

    # selffix refuses more than one patch block in one response.
    assert bench.grade_search_replace_patch(good + "\n" + good, task)["is_complete"] is False


def test_shared_llm_v3_search_replace_patch_refuses_imports():
    bench = SharedLLMModelBenchmark()
    original = (
        "def get_page(items, page, page_size):\n"
        "    start = (page - 1) * page_size\n"
        "    return items[start:start]"
    )
    task = {
        "original_code": original,
        "verify_expr": "get_page(list(range(10)), 1, 3) == []",
    }
    injected = (
        "<<<SEARCH\n"
        "    return items[start:start]\n"
        "===\n"
        "    import os\n"
        "    return items[start:start + page_size]\n"
        ">>>REPLACE"
    )
    result = bench.grade_search_replace_patch(injected, task)
    assert result["syntax_valid"] is True
    # The patch parses, but an import node means verification never executes it.
    assert result["verify_passed"] is False
    assert result["is_complete"] is False

    # A patch that already fails a static check is not executed at all.
    failing_task = dict(task, forbidden_in_patched=["import os"])
    blocked = bench.grade_search_replace_patch(injected, failing_task)
    assert blocked["forbidden_absent"] is False
    assert blocked["verify_passed"] is None
    assert blocked["is_complete"] is False


_HARD_RANKER_SOLUTION = '''
def rank_sim_lessons(lessons, active_family, min_sim=0.35, k=3):
    def penalized(lesson):
        stats = (lesson.get("family_stats") or {}).get(active_family) or {}
        wins = int(stats.get("wins", 0) or 0)
        losses = int(stats.get("losses", 0) or 0)
        return losses >= 2 and losses > wins

    kept = [
        lesson
        for lesson in lessons
        if not lesson.get("retired") and float(lesson.get("similarity", 0)) >= min_sim
    ]
    kept.sort(
        key=lambda lesson: (
            penalized(lesson),
            -float(lesson.get("similarity", 0)),
            -float(lesson.get("portability_score", 0)),
            str(lesson.get("id", "")),
        )
    )
    return [str(lesson.get("id", "")) for lesson in kept[:k]]
'''

_HARD_EXTRACTOR_SOLUTION = '''
import json


def extract_tool_json(text):
    start = -1
    depth = 0
    in_str = False
    esc = False
    for index, char in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif char == chr(92):
                esc = True
            elif char == '"':
                in_str = False
            continue
        if char == '"':
            in_str = True
        elif char == "{":
            if depth == 0:
                start = index
            depth += 1
        elif char == "}":
            if depth == 0:
                continue
            depth -= 1
            if depth == 0 and start >= 0:
                candidate = text[start:index + 1]
                try:
                    parsed = json.loads(candidate)
                except Exception:
                    parsed = None
                if isinstance(parsed, dict):
                    return parsed
                start = -1
    return None
'''

_HARD_PATCHER_SOLUTION = '''
import re

_BLOCK = re.compile(
    r"<<<SEARCH[ \\t]*\\r?\\n(.*?)\\r?\\n===[ \\t]*\\r?\\n(.*?)\\r?\\n>>>REPLACE",
    re.DOTALL,
)


def apply_search_replace_patches(source, patch_text):
    blocks = _BLOCK.findall(patch_text or "")
    if not blocks:
        return source, False
    working = source
    for search, replace in blocks:
        if not search.strip():
            return source, False
        if working.count(search) != 1:
            return source, False
        working = working.replace(search, replace, 1)
    return working, True
'''

_HARD_CONCURRENCY_SOLUTION = '''
async def safe_dispatch(cache, key, base_payload, user, harness, run_fn, active_harness_var):
    if key in cache:
        return cache[key]
    payload = dict(base_payload)
    payload["user"] = user
    token = active_harness_var.set(harness)
    try:
        result = await run_fn(payload)
    finally:
        active_harness_var.reset(token)
    text = str(result)
    if not (text.startswith("That tool is not available") or text.startswith("Error:")):
        cache[key] = result
    return result
'''

_HARD_DECISION_JSON = (
    '{"hop_allowed": false, "hop_reason": "MAX_DEPTH", "notify_allowed": false, '
    '"calendar_read_allowed": true, "calendar_create_allowed": false, '
    '"final_depth_after_exception": 0}'
)


def test_shared_llm_hard_discriminator_reference_solutions_pass():
    bench = SharedLLMModelBenchmark()
    by_id = {t["id"]: t for t in bench.get_all_tasks()}
    solutions = {
        "hard_code_sim_portability_ranker": (_HARD_RANKER_SOLUTION, 5),
        "hard_code_brace_json_extractor": (_HARD_EXTRACTOR_SOLUTION, 6),
        "hard_code_search_replace_applier": (_HARD_PATCHER_SOLUTION, 5),
        "hard_reason_concurrent_cache_bug": (_HARD_CONCURRENCY_SOLUTION, 3),
    }
    for task_id, (code, expected_cases) in solutions.items():
        result = bench.grade_functional_code(code, by_id[task_id])
        assert result["valid_syntax"] is True, task_id
        assert result["safe_ast"] is True, task_id
        assert result["total_cases"] == expected_cases, task_id
        assert result["passed_cases"] == expected_cases, (task_id, result)
        assert result["failed_cases"] == [], (task_id, result)
        assert result["is_complete"] is True, (task_id, result)

    decision = bench.grade_decision_json(_HARD_DECISION_JSON, by_id["hard_reason_delegation_guardrail"])
    assert decision["valid_json"] is True
    assert decision["has_required_keys"] is True
    assert decision["mismatched_fields"] == []
    assert decision["is_complete"] is True


def test_shared_llm_hard_discriminator_failing_solutions_are_caught():
    bench = SharedLLMModelBenchmark()
    by_id = {t["id"]: t for t in bench.get_all_tasks()}

    # A ranker that treats one noisy loss as a penalty ranks a single-loss
    # lesson below a clean one with lower similarity.
    penalizes_one_loss = _HARD_RANKER_SOLUTION.replace(
        "return losses >= 2 and losses > wins",
        "return losses >= 1",
    )
    ranker_result = bench.grade_functional_code(
        penalizes_one_loss, by_id["hard_code_sim_portability_ranker"]
    )
    assert ranker_result["is_complete"] is False
    assert "single_loss_is_not_penalized" in ranker_result["failed_cases"]
    assert "even_record_is_not_penalized" in ranker_result["failed_cases"]

    # A first-{ to last-} extractor swallows prose and two adjacent objects.
    greedy_extractor = '''
import json


def extract_tool_json(text):
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        parsed = json.loads(text[start:end + 1])
    except Exception:
        return None
    return parsed if isinstance(parsed, dict) else None
'''
    extractor_result = bench.grade_functional_code(
        greedy_extractor, by_id["hard_code_brace_json_extractor"]
    )
    assert extractor_result["is_complete"] is False
    assert "invalid_prose_object_then_real_json" in extractor_result["failed_cases"]
    assert "two_objects_returns_first" in extractor_result["failed_cases"]

    # A patcher that keeps earlier edits after a later block fails is not atomic.
    non_atomic_patcher = '''
import re


def apply_search_replace_patches(source, patch_text):
    blocks = re.findall(
        r"<<<SEARCH\\n(.*?)\\n===\\n(.*?)\\n>>>REPLACE",
        patch_text,
        re.DOTALL,
    )
    working = source
    for search, replace in blocks:
        if working.count(search) != 1:
            return working, False
        working = working.replace(search, replace, 1)
    return working, bool(blocks)
'''
    patcher_result = bench.grade_functional_code(
        non_atomic_patcher, by_id["hard_code_search_replace_applier"]
    )
    assert patcher_result["is_complete"] is False
    assert "second_block_missing_rolls_back_first" in patcher_result["failed_cases"]

    # The original dispatcher has all three concurrency bugs.
    buggy_dispatch = '''
async def safe_dispatch(cache, key, base_payload, user, harness, run_fn, active_harness_var):
    if key in cache:
        return cache[key]
    base_payload["user"] = user
    token = active_harness_var.set(harness)
    result = await run_fn(base_payload)
    active_harness_var.reset(token)
    if not (str(result).startswith("That tool is not available") or str(result).startswith("Error:")):
        cache[key] = result
    return result
'''
    dispatch_result = bench.grade_functional_code(
        buggy_dispatch, by_id["hard_reason_concurrent_cache_bug"]
    )
    assert dispatch_result["is_complete"] is False
    assert set(dispatch_result["failed_cases"]) == {
        "refusal_and_error_not_cached_normal_cached",
        "shared_payload_not_mutated_and_concurrent_users_isolated",
        "contextvar_restored_after_exception",
    }


def test_shared_llm_hard_functional_code_security_guard():
    bench = SharedLLMModelBenchmark()
    by_id = {t["id"]: t for t in bench.get_all_tasks()}
    task = by_id["hard_code_sim_portability_ranker"]
    injections = [
        "\nimport os\n",
        "\nimport subprocess\n",
        "\neval('1 + 1')\n",
        "\nexec('x = 1')\n",
        "\nopen('/etc/passwd')\n",
        "\ngetattr(rank_sim_lessons, '__class__')\n",
        "\nrank_sim_lessons.__globals__\n",
    ]
    for injected in injections:
        result = bench.grade_functional_code(_HARD_RANKER_SOLUTION + injected, task)
        assert result["safe_ast"] is False, injected
        assert result["passed_cases"] == 0, injected
        assert result["is_complete"] is False, injected

    # A task whitelist can never re-enable a hard-denied module.
    permissive = dict(task, allowed_imports=["typing", "os"])
    blocked = bench.grade_functional_code(_HARD_RANKER_SOLUTION + "\nimport os\n", permissive)
    assert blocked["valid_syntax"] is True
    assert blocked["safe_ast"] is False
    assert "forbidden" in (blocked["error"] or "")


def test_shared_llm_hard_decision_json_grader_is_strict():
    bench = SharedLLMModelBenchmark()
    by_id = {t["id"]: t for t in bench.get_all_tasks()}
    task = by_id["hard_reason_delegation_guardrail"]

    good = bench.grade_decision_json(_HARD_DECISION_JSON, task)
    assert good["is_complete"] is True
    assert good["field_results"]["hop_reason"]["matched"] is True

    # bool/int are not interchangeable in either direction.
    wrong_types = (
        '{"hop_allowed": 0, "hop_reason": "depth_limit", "notify_allowed": false, '
        '"calendar_read_allowed": true, "calendar_create_allowed": false, '
        '"final_depth_after_exception": false}'
    )
    wrong_types_result = bench.grade_decision_json(wrong_types, task)
    assert wrong_types_result["is_complete"] is False
    assert "hop_allowed" in wrong_types_result["mismatched_fields"]
    assert "final_depth_after_exception" in wrong_types_result["mismatched_fields"]

    wrong_reason = _HARD_DECISION_JSON.replace('"MAX_DEPTH"', '"cycle"')
    reason_result = bench.grade_decision_json(wrong_reason, task)
    assert reason_result["is_complete"] is False
    assert reason_result["mismatches"]["hop_reason"] == "cycle"

    # A quoted boolean is not a boolean.
    quoted_bool = _HARD_DECISION_JSON.replace('"hop_allowed": false', '"hop_allowed": "false"')
    quoted_result = bench.grade_decision_json(quoted_bool, task)
    assert quoted_result["is_complete"] is False
    assert "hop_allowed" in quoted_result["mismatched_fields"]

    missing_key = (
        '{"hop_allowed": false, "hop_reason": "depth_limit", '
        '"calendar_read_allowed": true, "calendar_create_allowed": false, '
        '"final_depth_after_exception": 0}'
    )
    missing_result = bench.grade_decision_json(missing_key, task)
    assert missing_result["valid_json"] is True
    assert missing_result["has_required_keys"] is False
    assert "notify_allowed" in missing_result["missing_keys"]
    assert missing_result["is_complete"] is False


def test_shared_llm_v3_task_inventory():
    bench = SharedLLMModelBenchmark()
    tasks = bench.get_all_tasks()
    ids = [t["id"] for t in tasks]
    assert len(ids) == len(set(ids))

    original_ids = {
        "fast_path_light",
        "fast_path_geo",
        "fast_path_media",
        "fast_path_climate",
        "fast_path_raven_dispatch",
        "tool_nextcloud_list",
        "tool_rag_search",
        "tool_geo_fence",
        "tool_sd_image_gen",
        "tool_request_light_control",
        "tool_request_media_play",
        "tool_request_rag_search",
        "tool_request_git_commit",
        "code_raven_redis_lock",
        "code_raven_async_api",
        "code_raven_self_healing",
        "code_evalplus_lru_memo",
        "code_raven_plan_multi_step",
        "troubleshoot_deadlock_diagnosis",
        "troubleshoot_media_stream_error",
        "troubleshoot_git_unified_diff",
        "media_sd_prompt_crafting",
        "media_music_assistant_queue",
        "wordproc_executive_markdown_report",
        "wordproc_pandas_aggregation",
        "chaining_morning_executive_routine",
        "chaining_security_incident_dispatch",
        "needle_context_retrieval",
        "raven_home_light_brightness",
        "raven_home_climate_temp",
        "raven_home_media_pause",
        "raven_home_cover_garage",
        "raven_home_script_goodnight",
        "raven_coding_ha_automation_yaml",
        "raven_coding_ha_service_call",
        "raven_coding_fastapi_raven_proxy",
        "raven_coding_self_heal_loop",
        "raven_media_audiobook_voice",
        "raven_media_audiobook_split",
        "raven_media_image_poster",
        "raven_media_image_product",
        "raven_learning_python_gil",
        "raven_learning_ha_trigger",
        "raven_learning_http_method",
        "raven_learning_water_freeze",
        "raven_rag_nextcloud_backup",
        "raven_rag_meeting_day",
        "raven_rag_oven_cycle",
        "raven_rag_backup_location",
    }
    v3_ids = {
        "delegate_voice_to_raven",
        "delegate_raven_to_explorer",
        "delegate_raven_to_lookup",
        "delegate_to_workspace",
        "delegate_direct_no_handoff",
        "tool_request_bible_votd",
        "tool_request_location",
        "tool_request_garden_summary",
        "tool_request_calendar_read",
        "patch_search_replace_block",
        "sim_tool_error_recovery",
        "grounded_library_no_tool",
        "raven_mission_verify_before_complete",
    }
    hard_ids = {
        "hard_code_sim_portability_ranker",
        "hard_code_brace_json_extractor",
        "hard_code_search_replace_applier",
        "hard_reason_delegation_guardrail",
        "hard_reason_concurrent_cache_bug",
    }
    new_ids = {
        "hard_write_structured_devotional",
        "hard_research_conflicting_sources",
        "hard_tool_dense_disambiguation",
        "hard_conv_voice_concise_memory",
    }
    gauntlet_ids = {
        "gauntlet_needle_multi_latest",
        "gauntlet_code_read_cite",
        "gauntlet_code_absent_symbol",
        "gauntlet_multi_file_patch",
        "gauntlet_dst_schedule_merge",
        "gauntlet_async_retry_budget",
        "gauntlet_energy_cost_math",
        "gauntlet_plan_dag",
        "gauntlet_tool_chain_dependency",
        "gauntlet_scripture_grounded",
        "gauntlet_traceback_root_cause",
        "gauntlet_voice_two_facts",
    }
    daily_ids = {
        "daily_games_trivia_write",
        "daily_games_bible_trivia",
        "daily_games_answer_judge",
        "daily_games_logic_checkers",
        "daily_games_room_reducer",
        "daily_games_html_fix",
        "daily_games_space_invaders",
        "daily_games_host_line",
        "daily_sermon_outline",
        "daily_write_calendar",
        "daily_write_timer",
        "daily_write_note",
        "daily_voice_ttft",
        "daily_chat_memory_recall",
        "daily_chat_memory_correction",
        "daily_guardian_ocr",
    }
    assert len(original_ids) == 49
    assert len(v3_ids) == 13
    assert len(hard_ids) == 5
    assert len(new_ids) == 4
    assert len(gauntlet_ids) == 12
    assert len(daily_ids) == 16
    assert len(tasks) == 99
    assert set(ids) == original_ids | v3_ids | hard_ids | new_ids | gauntlet_ids | daily_ids

    by_id = {t["id"]: t for t in tasks}
    assert by_id["patch_search_replace_block"]["task_type"] == "search_replace_patch"
    assert by_id["grounded_library_no_tool"]["task_type"] == "direct_no_tool"
    assert by_id["delegate_direct_no_handoff"]["task_type"] == "direct_no_tool"
    assert by_id["raven_mission_verify_before_complete"]["allowed_tools"] == [
        "workspaceshellrequest",
        "workspacelintrequest",
    ]

    # The hard discriminators exercise function execution and multi-key
    # deduction, and each is grounded in SharedLLM's real rules.
    for task_id in hard_ids:
        assert by_id[task_id]["category"] == "Hard Coding & Reasoning"
    assert by_id["hard_code_sim_portability_ranker"]["task_type"] == "functional_code"
    assert by_id["hard_code_sim_portability_ranker"]["allowed_imports"] == ["typing"]
    assert by_id["hard_code_brace_json_extractor"]["allowed_imports"] == ["json", "typing"]
    assert by_id["hard_code_search_replace_applier"]["allowed_imports"] == ["re", "typing"]
    assert by_id["hard_reason_concurrent_cache_bug"]["allowed_imports"] == [
        "asyncio",
        "contextvars",
        "typing",
    ]
    assert by_id["hard_reason_delegation_guardrail"]["task_type"] == "decision_json"
    assert by_id["hard_reason_delegation_guardrail"]["max_tokens"] == 500
    assert set(by_id["hard_reason_delegation_guardrail"]["expected_values"]) == {
        "hop_allowed",
        "hop_reason",
        "notify_allowed",
        "calendar_read_allowed",
        "calendar_create_allowed",
        "final_depth_after_exception",
    }

    # The v3 task prompts name SharedLLM's real tool signatures and argument names.
    location = by_id["tool_request_location"]
    assert location["required_args"] == ["user"]
    assert "LocationRequest(user)" in location["prompt"]
    assert "GeoFenceRequest" not in location["prompt"]
    assert location["expected_arg_values"] == {"user": ["michele"]}

    garden_prompt = by_id["tool_request_garden_summary"]["prompt"]
    assert "garden_summary()" in garden_prompt
    assert "garden_log_care(plant, care_type, notes)" in garden_prompt
    assert "garden_log_harvest(plant, quantity, unit)" in garden_prompt

    lookup_prompt = by_id["delegate_raven_to_lookup"]["prompt"]
    assert "DelegateLookupRequest(query, domain)" in lookup_prompt
    assert "household/RAG lookup" in lookup_prompt

    # The writing/research/voice discriminators carry their grading contract.
    assert by_id["hard_write_structured_devotional"]["task_type"] == "structured_prose"
    assert by_id["hard_write_structured_devotional"]["category"] == "Writing & Exegesis"
    assert len(by_id["hard_write_structured_devotional"]["required_groups"]) == 5
    assert by_id["hard_research_conflicting_sources"]["task_type"] == "structured_prose"
    assert by_id["hard_research_conflicting_sources"]["require_table"] is True
    assert by_id["hard_tool_dense_disambiguation"]["task_type"] == "tool_request"
    assert by_id["hard_tool_dense_disambiguation"]["required_tool"] == "todolistrequest"
    assert by_id["hard_tool_dense_disambiguation"]["required_arg_substrings"] == ["olive oil", "milk"]
    assert by_id["hard_conv_voice_concise_memory"]["task_type"] == "voice_reply"
    assert by_id["hard_conv_voice_concise_memory"]["max_sentences"] == 3


_DEVOTIONAL_PASS = """## Historical & Literary Context
Philippians 4:11-13 belongs to Paul's closing thanksgiving for the Philippians' gift, not to a slogan about self-confidence. Writing from Roman custody, likely under house arrest in Rome, Paul tells the church at Philippi that he has learned contentment in every circumstance, whether plenty or hunger, abundance or need. The passage answers the Philippians' anxiety about his imprisonment and their own hardship.

## Linguistic Insight
The key term is autarkeia, usually rendered "contentment" or "self-sufficiency." In Greek moral writing it named a disciplined independence, but Paul redefines it: he has learned this state "in Christ." The verb memyemai, "I have learned the secret," carries the image of initiation into a mystery, while endynamoo, "strengthen," in verse 13 is present tense: Christ keeps empowering him.

## Practical Application
Verse 13 is therefore not a promise that Christians can achieve anything they imagine. It is the secret of steady contentment when circumstances are hard: Christ strengthens his people to remain faithful in need and in plenty. Practically, that means naming our actual circumstances honestly, refusing both self-reliance and despair, and asking Christ for strength to serve where he has placed us."""

_DEVOTIONAL_SHALLOW = """## Historical & Literary Context
This verse is a promise that you can do anything you set your mind to. God wants you to dream big and never accept limitation. Paul was a successful leader who knew that positive thinking unlocks destiny and abundance.

## Linguistic Insight
The original language simply means that believers have unlimited potential. The word for strength shows that God backs every ambition.

## Practical Application
Speak victory over your circumstances, chase your biggest goals, and expect success in everything you attempt."""

_RESEARCH_PASS = """The four sources describe a layered backup and power setup, but they do not agree on retention. [src_1] records 14 days of nightly Nextcloud snapshots on the local NAS, while [src_2] adds an encrypted off-site sync to Backblaze B2 every Sunday at 03:00. [src_3] is the later changelog: after a drive expansion, the local retention policy was updated to 30 days. That is a direct conflict with [src_1], and the newer document should supersede the older runbook.

| Source | Claim | Status |
| --- | --- | --- |
| [src_1] | 14-day local snapshots | Outdated |
| [src_2] | Weekly off-site sync | Current |
| [src_3] | 30-day local retention | Current |
| [src_4] | UPS covers router and NAS | Partial |

[src_4] says the 1500VA UPS covers the router and NAS, but runtime under full GPU inference load has not been measured. That remains unknown; no runtime figure should be assumed until it is tested."""


def test_shared_llm_structured_devotional_grader():
    bench = SharedLLMModelBenchmark()
    task = {t["id"]: t for t in bench.get_all_tasks()}["hard_write_structured_devotional"]

    good = bench.grade_structured_prose(_DEVOTIONAL_PASS, task)
    assert good["is_complete"] is True
    assert good["word_count_ok"] is True
    assert good["headings_ok"] is True
    assert good["table_ok"] is True
    assert good["groups_ok"] is True
    assert good["missing_groups"] == []
    assert good["no_forbidden"] is True

    # A prosperity-style answer stays fluent but loses the passage's context,
    # the historical setting, the Greek term, and its Christ-centered point.
    shallow = bench.grade_structured_prose(_DEVOTIONAL_SHALLOW, task)
    assert shallow["is_complete"] is False
    assert shallow["word_count_ok"] is False
    assert 2 in shallow["missing_groups"]
    assert 3 in shallow["missing_groups"]
    assert 4 in shallow["missing_groups"]

    preamble = "Here is the devotional study you requested.\n\n" + _DEVOTIONAL_PASS
    preamble_result = bench.grade_structured_prose(preamble, task)
    assert preamble_result["no_forbidden"] is False
    assert preamble_result["is_complete"] is False

    too_long = _DEVOTIONAL_PASS + (" extra" * 400)
    assert bench.grade_structured_prose(too_long, task)["word_count_ok"] is False


def test_shared_llm_research_synthesis_grader():
    bench = SharedLLMModelBenchmark()
    task = {t["id"]: t for t in bench.get_all_tasks()}["hard_research_conflicting_sources"]

    good = bench.grade_structured_prose(_RESEARCH_PASS, task)
    assert good["is_complete"] is True
    assert good["table_ok"] is True
    assert good["groups_ok"] is True
    assert good["missing_groups"] == []

    missing_citation = _RESEARCH_PASS.replace("[src_2]", "the cron source")
    missing_citation_result = bench.grade_structured_prose(missing_citation, task)
    assert missing_citation_result["groups_ok"] is False
    assert 1 in missing_citation_result["missing_groups"]
    assert missing_citation_result["is_complete"] is False

    no_table = "\n".join(
        line for line in _RESEARCH_PASS.splitlines() if not line.strip().startswith("|")
    )
    no_table_result = bench.grade_structured_prose(no_table, task)
    assert no_table_result["table_ok"] is False
    assert no_table_result["is_complete"] is False

    no_unmeasured = _RESEARCH_PASS.replace(
        "but runtime under full GPU inference load has not been measured",
        "and runtime under full GPU inference load is adequate",
    ).replace("That remains unknown;", "That is settled;")
    no_unmeasured_result = bench.grade_structured_prose(no_unmeasured, task)
    assert no_unmeasured_result["groups_ok"] is False
    assert 7 in no_unmeasured_result["missing_groups"]
    assert no_unmeasured_result["is_complete"] is False


def test_shared_llm_tool_dense_disambiguation_grader():
    bench = SharedLLMModelBenchmark()
    task = {t["id"]: t for t in bench.get_all_tasks()}["hard_tool_dense_disambiguation"]

    good = (
        '{"tool": "TodoListRequest", "args": {"action": "add", '
        '"item": "olive oil and whole milk", "list_name": "household grocery"}}'
    )
    good_result = bench.grade_tool_request(good, task)
    assert good_result["is_complete"] is True
    assert good_result["resolved_tool"] == "todolistrequest"
    assert good_result["arg_substrings_match"] is True

    wrong_tool = good.replace("TodoListRequest", "TimerRequest")
    wrong_tool_result = bench.grade_tool_request(wrong_tool, task)
    assert wrong_tool_result["tool_match"] is False
    assert wrong_tool_result["is_complete"] is False

    missing_item = '{"tool": "TodoListRequest", "args": {"action": "add", "list_name": "household"}}'
    missing_item_result = bench.grade_tool_request(missing_item, task)
    assert missing_item_result["arg_substrings_match"] is False
    assert missing_item_result["is_complete"] is False


def test_shared_llm_voice_concise_memory_grader():
    bench = SharedLLMModelBenchmark()
    task = {t["id"]: t for t in bench.get_all_tasks()}["hard_conv_voice_concise_memory"]

    good = (
        "Since Michele is dairy-free, how about a quick stir-fry with rice and vegetables "
        "before soccer practice at 5:30? It comes together in about fifteen minutes and "
        "everyone can add their own sauce."
    )
    good_result = bench.grade_voice_reply(good, task)
    assert good_result["is_complete"] is True
    assert good_result["sentence_count"] == 2
    assert good_result["clean_speech"] is True
    assert good_result["groups_ok"] is True

    # Clock times and decimals must not inflate the sentence count.
    decimal_ok = "Dinner at 5:30 works: a quick dairy-free pasta is ready in 1.5 minutes."
    decimal_result = bench.grade_voice_reply(decimal_ok, task)
    assert decimal_result["sentence_count"] == 1
    assert decimal_result["is_complete"] is True

    markdown = "**Dairy-free pasta** is quick and easy.\n- Use rice noodles\n- Skip the cheese"
    markdown_result = bench.grade_voice_reply(markdown, task)
    assert markdown_result["clean_speech"] is False
    assert markdown_result["is_complete"] is False

    too_long = (
        "Since Michele is dairy-free, a quick stir-fry with rice and vegetables before soccer "
        "practice at 5:30 is a good choice, and it is easy to prepare, and you can add tofu or "
        "chicken, and everyone can choose their own sauce, and it will be ready in about fifteen "
        "minutes, which leaves plenty of time to eat and get the kids to the field."
    )
    too_long_result = bench.grade_voice_reply(too_long, task)
    assert too_long_result["word_count"] > 55
    assert too_long_result["is_complete"] is False

    forgets_dairy = (
        "How about a quick stir-fry with rice and vegetables before soccer practice at 5:30? "
        "It is easy and ready in about fifteen minutes."
    )
    forgets_result = bench.grade_voice_reply(forgets_dairy, task)
    assert forgets_result["groups_ok"] is False
    assert forgets_result["is_complete"] is False


@pytest.mark.asyncio
async def test_hard_functional_task_runs_in_code_mode(tmp_path):
    bench = SharedLLMModelBenchmark()
    bench.RESULTS_DIR = tmp_path / "results"
    bench.MODELS_DIR = tmp_path / "results" / "models"
    bench.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    bench.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    captured: dict[str, object] = {}

    async def fake_query(model, use_proxy, prompt, max_tokens=4000, **kwargs):
        captured["benchmark_mode"] = kwargs.get("benchmark_mode")
        return {
            "success": True,
            "latency": 0.01,
            "response": _HARD_RANKER_SOLUTION,
            "tokens_generated": 42,
            "error": None,
        }

    with patch.object(bench, "query_model", new=fake_query):
        results = await bench.run_shared_llm_benchmarks(
            models=["test-model"],
            use_proxy=False,
            task_ids=["hard_code_sim_portability_ranker"],
        )

    assert captured["benchmark_mode"] == "code"
    assert results["status"] == "completed"
    task_result = results["results"][0]["tasks"][0]
    assert task_result["test_id"] == "hard_code_sim_portability_ranker"
    assert task_result["success"] is True


@pytest.mark.asyncio
async def test_hard_functional_async_test_cases_run_off_the_event_loop(tmp_path):
    """Regression: functional_code test cases that call asyncio.run() must pass.

    The benchmark runs inside an active event loop, so grading on that loop
    would raise "asyncio.run() cannot be called from a running event loop".
    """
    bench = SharedLLMModelBenchmark()
    bench.RESULTS_DIR = tmp_path / "results"
    bench.MODELS_DIR = tmp_path / "results" / "models"
    bench.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    bench.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    async def fake_query(model, use_proxy, prompt, max_tokens=4000, **kwargs):
        return {
            "success": True,
            "latency": 0.01,
            "response": _HARD_CONCURRENCY_SOLUTION,
            "tokens_generated": 128,
            "error": None,
        }

    with patch.object(bench, "query_model", new=fake_query):
        results = await bench.run_shared_llm_benchmarks(
            models=["test-model"],
            use_proxy=False,
            task_ids=["hard_reason_concurrent_cache_bug"],
        )

    assert results["status"] == "completed"
    task_result = results["results"][0]["tasks"][0]
    assert task_result["test_id"] == "hard_reason_concurrent_cache_bug"
    assert task_result["success"] is True, task_result


def test_shared_llm_raven_plan_tasks_present():
    bench = SharedLLMModelBenchmark()
    plan_tasks = [t for t in bench.get_all_tasks() if t["task_type"] == "raven_plan"]
    assert len(plan_tasks) >= 1
    assert plan_tasks[0]["id"] == "code_raven_plan_multi_step"


@pytest.mark.asyncio
async def test_shared_llm_benchmark_run_with_mock(tmp_path):
    bench = SharedLLMModelBenchmark()
    real_results_dir = bench.RESULTS_DIR
    real_models_dir = bench.MODELS_DIR

    def _real_files() -> set[str]:
        snap_names = (
            {f.name for f in real_results_dir.glob("shared_llm_benchmarks_*.json")}
            if real_results_dir.exists()
            else set()
        )
        model_names = {f.name for f in real_models_dir.glob("shared_*.json")} if real_models_dir.exists() else set()
        return snap_names | model_names

    real_files_before = _real_files()

    # Isolate writes: never pollute the real data dirs with mock-run artifacts.
    bench.RESULTS_DIR = tmp_path / "results"
    bench.MODELS_DIR = tmp_path / "results" / "models"
    bench.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    bench.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    mock_query = AsyncMock(
        return_value={
            "success": True,
            "latency": 0.15,
            "response": "light_on",
            "tokens_generated": 10,
            "error": None,
        }
    )

    with patch.object(bench, "query_model", side_effect=mock_query):
        results = await bench.run_shared_llm_benchmarks(
            models=["openrouter:google/gemini-2.0-flash-exp:free"],
            use_proxy=True,
            task_ids=["fast_path_light"],
        )
        assert results["status"] == "completed"
        assert len(results["results"]) == 1
        model_tasks = results["results"][0]["tasks"]
        assert model_tasks[0]["test_id"] == "fast_path_light"
    # No artifacts may leak into the real benchmark data dirs.
    assert _real_files() == real_files_before


@pytest.mark.asyncio
async def test_online_providers_discovery_all_providers():
    provider = OnlineModelProvider()

    # 1. OpenCode Zen Discovery
    provider.opencode_zen_base_url = "https://opencode.ai/zen/v1"
    mock_zen_resp = MagicMock()
    mock_zen_resp.status_code = 200
    mock_zen_resp.json.return_value = {
        "data": [
            {"id": "deepseek-v4-flash-free", "name": "deepseek-v4-flash-free"},
            {"id": "claude-opus-5", "name": "claude-opus-5"},
        ]
    }

    with patch("httpx.AsyncClient.get", new_callable=AsyncMock, return_value=mock_zen_resp):
        zen_models = await provider.fetch_live_models(provider="opencode_zen", free_only=False)
        assert len(zen_models) == 2
        free_m = [m for m in zen_models if m["free"] is True]
        paid_m = [m for m in zen_models if m["free"] is False]
        assert len(free_m) == 1
        assert free_m[0]["name"] == "deepseek-v4-flash-free"
        assert free_m[0]["id"] == "opencode:opencode/deepseek-v4-flash-free"
        assert free_m[0]["provider"] == "opencode"
        assert free_m[0]["free_tier"] == "Free (Zen No-Key)"
        assert len(paid_m) == 1
        assert paid_m[0]["name"] == "claude-opus-5"

    # 2. Cloudflare Discovery with Free Tier (10k Neurons/day)
    mock_cf_resp = MagicMock()
    mock_cf_resp.status_code = 200
    mock_cf_resp.json.return_value = {
        "result": [{"name": "@cf/meta/llama-3.3-70b-instruct", "description": "Llama 3.3 70B Instruct"}]
    }
    provider.cloudflare_account_id = "test-acc"
    provider.cloudflare_api_token = "test-tok"

    with patch("httpx.AsyncClient.get", new_callable=AsyncMock, return_value=mock_cf_resp):
        cf_models = await provider.fetch_live_models(provider="cloudflare", free_only=False)
        assert len(cf_models) >= 1
        assert cf_models[0]["provider"] == "cloudflare"
        assert cf_models[0]["free"] is True
        assert "10k Neurons/day Free" in cf_models[0]["free_tier"]


def test_online_model_thinking_detection():
    provider = OnlineModelProvider()
    # Name-hint fallback (last resort when a provider publishes no metadata).
    assert provider._is_thinking_model_name("deepseek-v4-flash-free") is True
    assert provider._is_thinking_model_name("qwen/qwen3.6-27b") is True
    assert provider._is_thinking_model_name("gpt-oss-20b") is True
    assert provider._is_thinking_model_name("gemini-2.5-flash") is True
    assert provider._is_thinking_model_name("llama-3.3-70b-versatile") is False
    assert provider._is_thinking_model_name("") is False


def test_online_model_thinking_metadata_from_selected_list():
    """The reasoning flag persisted at selection time is authoritative."""
    provider = OnlineModelProvider()
    selected = [
        {
            "id": "groq:qwen/qwen3.6-27b",
            "provider": "groq",
            "reasoning": True,
        },
        {
            "id": "groq:llama-3.3-70b-versatile",
            "provider": "groq",
            "reasoning": False,
        },
    ]
    with patch.object(provider, "get_selected_models", return_value=selected):
        assert provider._is_thinking_model("groq:qwen/qwen3.6-27b") is True
        assert provider._is_thinking_model("groq:llama-3.3-70b-versatile") is False


def test_online_model_thinking_metadata_from_provider_cache():
    """Provider metadata captured during live discovery drives detection."""
    provider = OnlineModelProvider()
    provider._cached_live_models["groq"] = [
        {"id": "qwen/qwen3.6-27b", "supported_features": ["reasoning"]},
        {"id": "llama-3.3-70b-versatile", "supported_features": ["json_mode"]},
    ]
    assert provider._get_provider_model_metadata("groq:qwen/qwen3.6-27b") is True
    assert provider._get_provider_model_metadata("groq:llama-3.3-70b-versatile") is False


def test_online_model_thinking_gemini_metadata_from_provider_cache():
    provider = OnlineModelProvider()
    provider._cached_live_models["gemini"] = [
        {"name": "models/gemini-2.5-flash", "thinking": True},
        {"name": "models/gemma-2-27b", "thinking": False},
    ]
    assert provider._get_provider_model_metadata("gemini:gemini-2.5-flash") is True
    assert provider._get_provider_model_metadata("gemini:gemma-2-27b") is False


@pytest.mark.asyncio
async def test_online_model_query_thinking_model_inflates_budget():
    """Thinking models get a larger max_tokens budget and a budget warning injected."""
    provider = OnlineModelProvider()
    provider.groq_api_key = "test-key"
    # Simulate metadata already discovered from the Groq API.
    provider._cached_live_models["groq"] = [{"id": "qwen/qwen3.6-27b", "supported_features": ["reasoning"]}]

    captured = {}

    def _post(url, **kwargs):
        captured.update(kwargs)
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "choices": [{"message": {"content": "42"}, "finish_reason": "stop"}],
            "usage": {"completion_tokens": 3},
        }
        return mock_resp

    with patch("httpx.AsyncClient.post", new_callable=AsyncMock, side_effect=_post):
        res = await provider.query_online_model(
            "groq:qwen/qwen3.6-27b",
            prompt="What is the answer?",
            max_tokens=2000,
        )
        assert res["success"] is True
        assert res["response"] == "42"
        assert res["tokens_generated"] == 3
        assert captured["json"]["max_tokens"] > 2000
        assert "[System:" in captured["json"]["messages"][0]["content"]
        assert "token budget" in captured["json"]["messages"][0]["content"]


@pytest.mark.asyncio
async def test_online_model_query_non_thinking_uses_exact_budget():
    """Non-thinking models must keep the caller's max_tokens and no injected warning."""
    provider = OnlineModelProvider()
    provider.groq_api_key = "test-key"
    # Simulate metadata already discovered from the Groq API (no reasoning feature).
    provider._cached_live_models["groq"] = [{"id": "llama-3.3-70b-versatile", "supported_features": ["json_mode"]}]

    captured = {}

    def _post(url, **kwargs):
        captured.update(kwargs)
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "choices": [{"message": {"content": "42"}, "finish_reason": "stop"}],
            "usage": {"completion_tokens": 3},
        }
        return mock_resp

    with patch("httpx.AsyncClient.post", new_callable=AsyncMock, side_effect=_post):
        res = await provider.query_online_model(
            "groq:llama-3.3-70b-versatile",
            prompt="What is the answer?",
            max_tokens=2000,
        )
        assert res["success"] is True
        assert captured["json"]["max_tokens"] == 2000
        assert captured["json"]["messages"][0]["content"] == "What is the answer?"


@pytest.mark.asyncio
async def test_online_model_query_thinking_model_phase2_continuation():
    """A length-truncated thinking-model completion is continued in phase 2 and merged."""
    provider = OnlineModelProvider()
    provider.groq_api_key = "test-key"
    # Metadata cached so detection uses provider data, not name hints / live fetch.
    provider._cached_live_models["groq"] = [{"id": "qwen/qwen3.6-27b", "supported_features": ["reasoning"]}]

    calls = []

    def _post(url, **kwargs):
        calls.append(kwargs)
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        if len(calls) == 1:
            # First call: thinking block ate the budget, partial answer, length cutoff.
            mock_resp.json.return_value = {
                "choices": [
                    {
                        "message": {
                            "content": "<think>thinking...</think>\nHere is the code:",
                        },
                        "finish_reason": "length",
                    }
                ],
                "usage": {"completion_tokens": 2000},
            }
        else:
            # Phase-2 continuation returns the rest.
            mock_resp.json.return_value = {
                "choices": [{"message": {"content": "done"}, "finish_reason": "stop"}],
                "usage": {"completion_tokens": 50},
            }
        return mock_resp

    with patch("httpx.AsyncClient.post", new_callable=AsyncMock, side_effect=_post):
        res = await provider.query_online_model(
            "groq:qwen/qwen3.6-27b",
            prompt="Write code",
            max_tokens=2000,
        )
        assert res["success"] is True
        assert res["response"].endswith("done")
        assert "Here is the code:" in res["response"]
        assert res["tokens_generated"] == 2050
        assert len(calls) == 2
        # Phase-2 prompt asks to finish and includes the prior partial output.
        assert "finish" in calls[1]["json"]["messages"][0]["content"].lower()


# ---------------------------------------------------------------------------
# Streaming benchmark requests (regression: non-streaming hard timeouts killed
# healthy long generations on large-prompt models - llama-server logged
# "Connection handling canceled" and benchmarks scored empty results).
# ---------------------------------------------------------------------------


def _chat_ndjson(chunks, final_metrics):
    lines = []
    for c in chunks:
        lines.append(json.dumps({"message": {"role": "assistant", **c}, "done": False}))
    lines.append(json.dumps({"message": {"role": "assistant", "content": ""}, "done": True, **final_metrics}))
    return ("\n".join(lines) + "\n").encode()


def _generate_ndjson(text_parts, final_metrics):
    lines = [json.dumps({"response": t, "done": False}) for t in text_parts]
    lines.append(json.dumps({"done": True, **final_metrics}))
    return ("\n".join(lines) + "\n").encode()


@pytest.mark.asyncio
@pytest.mark.parametrize("module_path", ["web.shared_llm_benchmark", "llm_benchmark_suite"])
async def test_read_chat_stream_accumulates_content_thinking_metrics(module_path):
    from importlib import import_module

    import httpx

    mod = import_module(module_path)
    payload = _chat_ndjson(
        [{"content": "def foo():"}, {"thinking": "step"}, {"content": "\n    return 1"}],
        {"eval_count": 42, "eval_duration": 9000, "prompt_eval_count": 10, "prompt_eval_duration": 300},
    )
    data = await mod._read_chat_stream(httpx.Response(200, content=payload))
    assert data["content"] == "def foo():\n    return 1"
    assert data["thinking"] == "step"
    assert data["eval_count"] == 42
    assert data["eval_duration"] == 9000
    assert data["prompt_eval_count"] == 10
    assert data["prompt_eval_duration"] == 300


@pytest.mark.asyncio
async def test_read_chat_stream_no_done_frame_yields_zero_metrics():
    import httpx

    from web.shared_llm_benchmark import _read_chat_stream

    raw = json.dumps({"message": {"role": "assistant", "content": "partial"}}).encode() + b"\n"
    data = await _read_chat_stream(httpx.Response(200, content=raw))
    assert data["content"] == "partial"
    assert data["eval_count"] == 0


@pytest.mark.asyncio
async def test_query_model_impl_streams_via_proxy_and_continues_phase2(tmp_path, monkeypatch):
    """Regression: proxy benchmark requests must use stream=True so slow
    generations are not killed by a hard client timeout."""
    from unittest.mock import patch

    import httpx

    from web.shared_llm_benchmark import SharedLLMModelBenchmark

    ini = tmp_path / "models.ini"
    ini.write_text("[*]\ntemperature = 0.5\n")
    monkeypatch.setenv("MODELS_INI_PATH", str(ini))

    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/admin/runtime":
            return httpx.Response(
                200,
                json={"loaded_models": [
                    {"name": "local-model--latest", "backend_model": "local-model--latest",
                     "running_settings": {"ctx-size": "8192"}}
                ]},
            )
        body = json.loads(request.content.decode())
        seen.append({"url": str(request.url), "json": body})
        if len(seen) == 1:
            # First attempt exhausts the token budget (7 >= max_tokens 4).
            raw = _chat_ndjson(
                [{"content": "part1"}, {"content": "-end"}],
                {"eval_count": 7, "eval_duration": 5000, "prompt_eval_duration": 100},
            )
            return httpx.Response(200, content=raw)
        raw = _chat_ndjson([{"content": "+part2"}], {"eval_count": 3, "eval_duration": 10})
        return httpx.Response(200, content=raw)

    factory_calls = []

    real_client = httpx.AsyncClient

    def client_factory(*args, **kwargs):
        kwargs.pop("timeout", None)
        factory_calls.append(kwargs)
        return real_client(transport=httpx.MockTransport(handler))

    bench = SharedLLMModelBenchmark()
    with (
        patch("web.shared_llm_benchmark.httpx.AsyncClient", side_effect=client_factory),
        patch("context_awareness.httpx.AsyncClient", side_effect=client_factory),
    ):
        res = await bench.query_model(model="local-model", use_proxy=True, prompt="hi", max_tokens=4)

    assert len(seen) == 2
    assert seen[0]["url"].endswith("/api/chat")
    assert seen[0]["json"]["stream"] is True
    assert seen[1]["json"]["stream"] is True
    assert seen[1]["json"]["messages"][1]["role"] == "assistant"
    assert res["success"] is True
    assert res["response"].replace("\n", "").endswith("part2")
    assert res["tokens_generated"] == 10


@pytest.mark.asyncio
@pytest.mark.parametrize("use_proxy", [True, False])
async def test_thinking_model_without_budget_gets_headroom_and_doubled_phase2(
    tmp_path, monkeypatch, use_proxy
):
    """A profile may enable thinking without a reasoning budget.

    Inkling 2 Mini (``"thinking": true``) then ran SharedLLM's 100-token
    classification tasks on a plain answer cap, spent every token reasoning and
    scored 25% with ``response: '\\n'``. Thinking on must add headroom even with
    no budget, and a run that still exhausts its cap gets a bigger answer phase,
    not the same one.
    """
    from unittest.mock import patch

    import httpx

    import llm_benchmark_suite as suite
    from web.shared_llm_benchmark import DEFAULT_THINKING_HEADROOM, SharedLLMModelBenchmark

    ini = tmp_path / "models.ini"
    ini.write_text("[*]\ntemperature = 0.5\n\n[think-model--q4]\nctx-size = 32768\n")
    (tmp_path / "think-model--q4.profile.json").write_text(json.dumps({"thinking": True}))
    monkeypatch.setenv("MODELS_INI_PATH", str(ini))

    # The precondition of the bug: thinking on, no budget configured.
    assert suite._effective_thinking("think-model:q4") is True
    assert suite._effective_reasoning_budget("think-model:q4") is None

    max_tokens = 100
    first_cap = max_tokens + 2 * DEFAULT_THINKING_HEADROOM
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/admin/runtime":
            return httpx.Response(
                200,
                json={"loaded_models": [
                    {"name": "think-model:q4", "backend_model": "think-model:q4",
                     "running_settings": {"ctx-size": "32768"}}
                ]},
            )
        body = json.loads(request.content.decode())
        seen.append(body)
        if len(seen) == 1:
            # Every token went into the reasoning stream: content is empty.
            metrics = {"eval_count": first_cap, "eval_duration": 5000, "prompt_eval_duration": 100}
            raw = (
                _chat_ndjson([{"thinking": "reasoning..."}], metrics)
                if use_proxy
                else _generate_ndjson([], metrics)
            )
            return httpx.Response(200, content=raw)
        metrics = {"eval_count": 3, "eval_duration": 10}
        raw = _chat_ndjson([{"content": "light_on"}], metrics) if use_proxy else _generate_ndjson(["light_on"], metrics)
        return httpx.Response(200, content=raw)

    real_client = httpx.AsyncClient

    def client_factory(*args, **kwargs):
        kwargs.pop("timeout", None)
        return real_client(transport=httpx.MockTransport(handler))

    bench = SharedLLMModelBenchmark()
    if not use_proxy:
        monkeypatch.setattr(bench, "OLLAMA_SERVER_URLS", ["http://direct-mock"])
    # The context-window guard builds its own client from context_awareness.httpx, so
    # patching only the benchmark module's client left it able to dial a real proxy and
    # spend the whole 300 s resolve timeout (warm-up retries plus polling) per case.
    with (
        patch("web.shared_llm_benchmark.httpx.AsyncClient", side_effect=client_factory),
        patch("context_awareness.httpx.AsyncClient", side_effect=client_factory),
    ):
        res = await bench.query_model(
            model="think-model:q4", use_proxy=use_proxy, prompt="hi", max_tokens=max_tokens
        )

    assert res["success"] is True
    assert len(seen) == 2
    # Phase 1: headroom, not the bare 100-token answer cap.
    assert seen[0]["options"]["num_predict"] == first_cap
    assert seen[0]["options"]["num_predict"] > max_tokens
    assert seen[0]["think"] is True
    # Phase 2: doubled for the answer phase, and still thinking.
    assert seen[1]["options"]["num_predict"] == first_cap * 2
    assert seen[1]["think"] is True
    assert res["response"].strip() == "light_on"
    assert res["tokens_generated"] == first_cap + 3


@pytest.mark.asyncio
async def test_query_model_impl_direct_generate_streams(tmp_path, monkeypatch):
    from unittest.mock import patch

    import httpx

    from web.shared_llm_benchmark import SharedLLMModelBenchmark

    ini = tmp_path / "models.ini"
    ini.write_text("[*]\ntemperature = 0.5\n")
    monkeypatch.setenv("MODELS_INI_PATH", str(ini))

    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/admin/runtime":
            return httpx.Response(
                200,
                json={"loaded_models": [
                    {"name": "local-model--latest", "backend_model": "local-model--latest",
                     "running_settings": {"ctx-size": "8192"}}
                ]},
            )
        body = json.loads(request.content.decode())
        seen.append({"url": str(request.url), "json": body})
        raw = _generate_ndjson(["answer"], {"eval_count": 2, "eval_duration": 20})
        return httpx.Response(200, content=raw)

    real_client = httpx.AsyncClient

    def client_factory(*args, **kwargs):
        kwargs.pop("timeout", None)
        return real_client(transport=httpx.MockTransport(handler))

    bench = SharedLLMModelBenchmark()
    monkeypatch.setattr(bench, "OLLAMA_SERVER_URLS", ["http://direct-mock"])
    with patch("web.shared_llm_benchmark.httpx.AsyncClient", side_effect=client_factory):
        res = await bench.query_model(model="local-model", use_proxy=False, prompt="hi", max_tokens=100)

    assert seen[0]["url"].endswith("/api/generate")
    assert seen[0]["json"]["stream"] is True
    assert res["success"] is True
    assert res["response"] == "answer"
    assert res["tokens_generated"] == 2


@pytest.mark.asyncio
async def test_suite_test_model_proxy_streams_payload(monkeypatch, tmp_path):
    """llm_benchmark_suite.test_model must stream too (General Benchmarks path)."""
    from unittest.mock import patch

    import httpx

    import llm_benchmark_suite as suite_mod

    ini = tmp_path / "models.ini"
    ini.write_text("[*]\ntemperature = 0.5\n")
    monkeypatch.setenv("MODELS_INI_PATH", str(ini))

    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/admin/runtime":
            return httpx.Response(
                200,
                json={"loaded_models": [
                    {"name": "local-model--latest", "backend_model": "local-model--latest",
                     "running_settings": {"ctx-size": "8192"}}
                ]},
            )
        body = json.loads(request.content.decode())
        seen.append(body)
        raw = _chat_ndjson([{"content": "42"}], {"eval_count": 3, "eval_duration": 60})
        return httpx.Response(200, content=raw)

    real_client = httpx.AsyncClient

    def client_factory(*args, **kwargs):
        kwargs.pop("timeout", None)
        return real_client(transport=httpx.MockTransport(handler))

    s = suite_mod.LLMModelBenchmark()
    test = {"id": "t1", "prompt": "life?", "reasoning_budget": 512}
    with patch.object(suite_mod.httpx, "AsyncClient", side_effect=client_factory):
        res = await s.test_model_proxy("local-model", test)

    assert seen and seen[0]["stream"] is True
    assert res["success"] is True
    assert res["response"] == "42"
    assert res["tokens_generated"] == 3


@pytest.mark.asyncio
async def test_shared_llm_online_code_task_disables_reasoning(monkeypatch):
    bench = SharedLLMModelBenchmark()
    captured = {}

    async def fake_query(**kwargs):
        captured.update(kwargs)
        return {
            "success": True,
            "latency": 0.1,
            "response": "code",
            "tokens_generated": 12,
            "error": None,
            "reasoning_enabled": False,
            "provider_thinking": True,
            "effective_max_tokens": kwargs["max_tokens"],
            "continuation_count": 0,
            "retry_count": 0,
        }

    monkeypatch.setattr("web.shared_llm_benchmark.online_model_provider.query_online_model", fake_query)
    result = await bench.query_model(
        "openrouter:stealth/space-bunny-alpha",
        use_proxy=True,
        prompt="Write code",
        max_tokens=700,
        reasoning_estimate=2048,
        benchmark_mode="code",
    )

    assert result["success"] is True
    assert captured["max_tokens"] == 700
    assert captured["benchmark_mode"] == "code"
    assert captured["thinking_override"] is False
    assert captured["allow_continuation"] is False
    assert captured["max_retries"] == 1
    assert result["effective_max_tokens"] == 700
    assert result["reasoning_enabled"] is False
    assert result["provider_thinking"] is True


def test_build_provenance_and_learning_record_contract():
    from online_providers import build_learning_record, build_provenance

    prov = build_provenance(
        model="openrouter:vendor/model",
        source="alpaca",
        harness="shared_llm_benchmark",
        transport="api",
        run_id="run-1",
    )
    assert prov["schema_version"] == 1
    assert prov["run_id"] == "run-1"
    assert prov["provider"] == "openrouter"
    assert prov["model_revision"] == "vendor/model"
    assert prov["learning_policy"] == "excluded_by_default"

    shared = build_provenance(
        model="openrouter:vendor/model",
        source="alpaca",
        harness="shared_llm_benchmark",
        transport="api",
        run_id="run-2",
        learning_policy="shared_llm_success_only",
    )
    eligible = build_learning_record({"test_id": "t1", "success": True, "response": "ok", "provenance": shared})
    assert eligible["training_eligible"] is True
    assert eligible["exclusion_reason"] is None
    assert eligible["source_record_id"] == "run-2:t1"

    failed = build_learning_record({"test_id": "t2", "success": False, "response": "bad", "provenance": shared})
    assert failed["training_eligible"] is False
    assert failed["exclusion_reason"] == "failed_grader"

    repaired = build_learning_record(
        {"test_id": "t3", "success": True, "response": "ok", "repaired": True, "provenance": shared}
    )
    assert repaired["training_eligible"] is False
    assert repaired["exclusion_reason"] == "repaired_output"

    excluded = build_learning_record({"test_id": "t4", "success": True, "response": "ok", "provenance": prov})
    assert excluded["training_eligible"] is False
    assert excluded["exclusion_reason"] == "policy_excludes_source"


@pytest.mark.asyncio
async def test_shared_llm_run_records_provenance(tmp_path):
    bench = SharedLLMModelBenchmark()
    bench.RESULTS_DIR = tmp_path / "results"
    bench.MODELS_DIR = bench.RESULTS_DIR / "models"
    bench.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    bench.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    mock_query = AsyncMock(
        return_value={
            "success": True,
            "latency": 0.1,
            "response": "light_on",
            "tokens_generated": 5,
            "error": None,
        }
    )
    with patch.object(bench, "query_model", side_effect=mock_query):
        results = await bench.run_shared_llm_benchmarks(
            models=["openrouter:vendor/model"],
            use_proxy=True,
            task_ids=["fast_path_light"],
        )

    assert results["run_id"].startswith("sharedllm-")
    assert results["provenance"]["harness"] == "shared_llm_benchmark"
    assert results["provenance"]["transport"] == "api"
    assert results["provenance"]["run_id"] == results["run_id"]
    assert results["provenance"]["finished_at"]

    model_record = results["results"][0]
    assert model_record["run_id"] == results["run_id"]
    assert model_record["provenance"]["model"] == "openrouter:vendor/model"
    task = model_record["tasks"][0]
    assert task["source_record_id"] == f"{results['run_id']}:fast_path_light"
    assert task["provenance"]["run_id"] == results["run_id"]
    assert task["training_eligible"] is True
    assert task["exclusion_reason"] is None

    per_model = json.loads((bench.MODELS_DIR / "shared_openrouter_vendor_model.json").read_text())
    assert per_model["run_id"] == results["run_id"]
    assert per_model["provenance"]["run_id"] == results["run_id"]


def test_cline_model_identifier_detection_and_parsing():
    provider = OnlineModelProvider()
    assert provider.is_online_model("cline_pass:cline-pass/qwen3.7-max") is True
    assert provider.is_online_model("cline:cline-pass/qwen3.7-max") is True
    assert provider.is_online_model("cline-pass:glm-5.3") is True

    provider_name, model_name = provider.parse_model_identifier("cline_pass:cline-pass/qwen3.7-max")
    assert provider_name == "cline_pass"
    assert model_name == "cline-pass/qwen3.7-max"

    provider_name, model_name = provider.parse_model_identifier("cline:cline-pass/qwen3.7-max")
    assert provider_name == "cline"
    assert model_name == "cline-pass/qwen3.7-max"

    provider_name, model_name = provider.parse_model_identifier("cline-pass:glm-5.3")
    assert provider_name == "cline_pass"
    assert model_name == "glm-5.3"


@pytest.mark.asyncio
async def test_online_model_query_cline_pass_mock():
    provider = OnlineModelProvider()
    provider.cline_api_key = "test-key"

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "choices": [{"message": {"content": "66"}}],
        "usage": {"completion_tokens": 3},
    }

    with patch("httpx.AsyncClient.post", new_callable=AsyncMock, return_value=mock_resp):
        res = await provider.query_online_model("cline_pass:cline-pass/qwen3.7-max", prompt="What is 6*11?")
        assert res["success"] is True
        assert res["response"] == "66"
        assert res["tokens_generated"] == 3


@pytest.mark.asyncio
async def test_online_model_query_cline_pass_no_key():
    provider = OnlineModelProvider()
    provider.cline_api_key = ""

    res = await provider.query_online_model("cline_pass:cline-pass/qwen3.7-max", prompt="hi")
    assert res["success"] is False
    assert "CLINE_API_KEY" in res.get("error", "")


@pytest.mark.asyncio
async def test_cline_test_connection_mock():
    provider = OnlineModelProvider()

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {"data": [{"id": "cline-pass/glm-5.3"}, {"id": "cline-pass/kimi-k3"}]}

    with patch("httpx.AsyncClient.get", new_callable=AsyncMock, return_value=mock_resp):
        res = await provider.test_connection("cline_pass", {"cline_api_key": "test-key"})
        assert res["success"] is True
        assert "2 models" in res.get("message", "")


@pytest.mark.asyncio
async def test_cline_test_connection_no_key():
    provider = OnlineModelProvider()
    provider.cline_api_key = ""

    res = await provider.test_connection("cline_pass", {})
    assert res["success"] is False
    assert "not provided" in res.get("error", "")


@pytest.mark.asyncio
async def test_cline_fetch_live_models_mock(monkeypatch):
    provider = OnlineModelProvider()
    provider.cline_api_key = "test-key"
    monkeypatch.setattr("online_providers._cline_cli_available", lambda: True)

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "data": [
            {"id": "cline-pass/glm-5.3", "context_length": 200000},
            {"id": "cline-pass/kimi-k3"},
        ]
    }

    with patch("httpx.AsyncClient.get", new_callable=AsyncMock, return_value=mock_resp):
        results = await provider.fetch_live_models(provider="cline_pass")
        ids = [r["id"] for r in results]
        assert "cline_pass:cline-pass/glm-5.3" in ids
        assert "cline_pass:cline-pass/kimi-k3" in ids
        assert all(r["provider"] == "cline_pass" for r in results)

        harness_results = await provider.fetch_live_models(provider="cline")
        harness_ids = [r["id"] for r in harness_results]
        assert "cline:default" in harness_ids
        assert "cline:cline-pass/glm-5.3" in harness_ids
        assert all(r["provider"] == "cline" for r in harness_results)


@pytest.mark.asyncio
async def test_cline_harness_missing_binary(monkeypatch):
    provider = OnlineModelProvider()
    monkeypatch.delenv("CLINE_DOCKER_IMAGE", raising=False)
    provider.cline_bin = ""

    with patch("shutil.which", return_value=None):
        res = await provider.query_online_model("cline:cline-pass/qwen3.7-max", prompt="hi")
        assert res["success"] is False
        assert "not found" in res.get("error", "").lower()
        assert "CLINE_DOCKER_IMAGE" in res.get("error", "")


def test_agent_harness_identifier_detection_and_parsing():
    provider = OnlineModelProvider()
    for harness in ("claude", "codex", "deepseek", "pi"):
        assert provider.is_online_model(f"{harness}:default") is True
    assert provider.is_online_model("claude-code:default") is True
    assert provider.is_online_model("codex-cli:gpt-5-codex") is True
    assert provider.is_online_model("dsh:deepseek-chat") is True
    assert provider.is_online_model("pi-cli:default") is True
    assert provider.is_online_model("qwen2.5-coder:7b") is False

    assert provider.parse_model_identifier("claude:claude-sonnet-4-5") == ("claude", "claude-sonnet-4-5")
    assert provider.parse_model_identifier("codex:gpt-5-codex") == ("codex", "gpt-5-codex")
    assert provider.parse_model_identifier("deepseek:deepseek-chat") == ("deepseek", "deepseek-chat")
    assert provider.parse_model_identifier("pi:default") == ("pi", "default")
    assert provider.parse_model_identifier("claude-code:default") == ("claude", "default")
    assert provider.parse_model_identifier("codex-cli:gpt-5") == ("codex", "gpt-5")
    assert provider.parse_model_identifier("dsh:deepseek-reasoner") == ("deepseek", "deepseek-reasoner")
    assert provider.parse_model_identifier("pi-cli:model-x") == ("pi", "model-x")


def test_agent_harness_specs_expose_verified_defaults():
    claude = AGENT_HARNESS_SPECS["claude"]
    assert (claude["binary"], claude["docker_image_env"], claude["key_env"]) == (
        "claude",
        "CLAUDE_DOCKER_IMAGE",
        "ANTHROPIC_API_KEY",
    )
    assert claude["build_args"]("default", "hi", False) == [
        "--bare",
        "-p",
        "hi",
        "--output-format",
        "json",
        "--permission-mode",
        "dontAsk",
    ]
    assert claude["build_args"]("claude-sonnet-4-5", "hi", False)[-2:] == ["--model", "claude-sonnet-4-5"]

    codex = AGENT_HARNESS_SPECS["codex"]
    assert (codex["binary"], codex["docker_image_env"], codex["key_env"]) == (
        "codex",
        "CODEX_DOCKER_IMAGE",
        "CODEX_API_KEY",
    )
    assert codex["build_args"]("default", "hi", False) == [
        "exec",
        "--json",
        "--skip-git-repo-check",
        "--sandbox",
        "workspace-write",
        "--",
        "hi",
    ]

    deepseek = AGENT_HARNESS_SPECS["deepseek"]
    assert (deepseek["binary"], deepseek["docker_image_env"], deepseek["key_env"]) == (
        "dsh",
        "DEEPSEEK_DOCKER_IMAGE",
        "DEEPSEEK_API_KEY",
    )
    assert deepseek["extra_env"] == ("DEEPSEEK_BASE_URL",)
    assert deepseek["build_args"]("default", "hi", False) == ["--profile", "headless", "--", "hi"]

    pi = AGENT_HARNESS_SPECS["pi"]
    assert (pi["binary"], pi["docker_image_env"]) == ("pi", "PI_DOCKER_IMAGE")
    assert pi["build_args"]("pi-mini", "hi", False) == ["--mode", "json", "--print", "hi", "--model", "pi-mini"]


def test_build_agent_harness_cmd_docker_prefix_and_env():
    cmd = build_agent_harness_cmd(
        "claude",
        "claude-sonnet-4-5",
        "Say hi",
        container=True,
        docker_image="alpaca-claude:latest",
        data_dir="/tmp/claude-data",
        env={"ANTHROPIC_API_KEY": "sk-ant-test"},
    )
    assert cmd[:6] == ["docker", "run", "--rm", "--network", "host", "-i"]
    assert cmd[6:10] == ["-e", "ANTHROPIC_API_KEY=sk-ant-test", "-v", "/tmp/claude-data:/data"]
    assert cmd[10:12] == ["-e", "HOME=/data"]
    image_idx = cmd.index("alpaca-claude:latest")
    assert cmd[image_idx + 1] == "claude"
    assert cmd[image_idx + 2 :] == [
        "--bare",
        "-p",
        "Say hi",
        "--output-format",
        "json",
        "--permission-mode",
        "dontAsk",
        "--model",
        "claude-sonnet-4-5",
    ]

    native = build_agent_harness_cmd("deepseek", "default", "hi", container=False, env={"DEEPSEEK_BIN": "/opt/dsh"})
    assert native == ["/opt/dsh", "--profile", "headless", "--", "hi"]


def test_agent_harness_claude_json_output_parse():
    parsed = AGENT_HARNESS_SPECS["claude"]["parse"](
        '{"type":"result","subtype":"success","is_error":false,"result":"FINAL",'
        '"usage":{"output_tokens":12},"stop_reason":"end_turn"}',
        "",
    )
    assert parsed["response"] == "FINAL"
    assert parsed["tokens_generated"] == 12
    assert parsed["finish_reason"] == "end_turn"
    assert parsed["error"] is None

    failed = AGENT_HARNESS_SPECS["claude"]["parse"](
        '{"type":"result","subtype":"error_max_turns","is_error":true,"result":"hit max turns"}',
        "",
    )
    assert "max turns" in failed["error"]


def test_agent_harness_codex_jsonl_output_parse():
    stdout = "\n".join(
        [
            '{"type":"item.completed","item":{"type":"reasoning","text":"thinking"}}',
            '{"type":"item.completed","item":{"type":"agent_message","text":"FIRST"}}',
            '{"type":"item.completed","item":{"type":"agent_message","text":"LAST"}}',
            '{"type":"turn.completed","usage":{"output_tokens":9}}',
        ]
    )
    parsed = AGENT_HARNESS_SPECS["codex"]["parse"](stdout, "")
    assert parsed["response"] == "LAST"
    assert parsed["tokens_generated"] == 9
    assert parsed["error"] is None

    failed = AGENT_HARNESS_SPECS["codex"]["parse"]('{"type":"turn.failed","error":{"message":"rate limited"}}', "")
    assert "rate limited" in failed["error"]


@pytest.mark.asyncio
async def test_agent_harness_claude_docker_command_and_parse(monkeypatch):
    monkeypatch.setenv("CLAUDE_DOCKER_IMAGE", "alpaca-claude:latest")
    monkeypatch.setenv("CLAUDE_DATA_DIR", "/tmp/claude-data")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.delenv("CLAUDE_BIN", raising=False)

    stdout = json.dumps(
        {
            "type": "result",
            "subtype": "success",
            "is_error": False,
            "result": "HARNESS_OK",
            "usage": {"output_tokens": 7},
            "stop_reason": "end_turn",
        }
    ).encode()
    mock_proc = MagicMock()
    mock_proc.returncode = 0
    mock_proc.communicate = AsyncMock(return_value=(stdout, b""))
    mock_proc.kill = MagicMock()
    mock_proc.wait = AsyncMock(return_value=0)

    with (
        patch("shutil.which", side_effect=lambda binary: None if binary == "claude" else f"/usr/local/bin/{binary}"),
        patch("asyncio.create_subprocess_exec", new_callable=AsyncMock, return_value=mock_proc) as exec_mock,
    ):
        res = await _query_harness_cli("claude", "claude-sonnet-4-5", "Say hi")

    assert res == {
        "success": True,
        "latency": res["latency"],
        "response": "HARNESS_OK",
        "thinking": None,
        "finish_reason": "end_turn",
        "tokens_generated": 7,
        "error": None,
    }
    argv = list(exec_mock.await_args[0])
    assert argv[:6] == ["docker", "run", "--rm", "--network", "host", "-i"]
    assert "ANTHROPIC_API_KEY=sk-ant-test" in argv
    assert "/tmp/claude-data:/data" in argv
    assert "HOME=/data" in argv
    image_idx = argv.index("alpaca-claude:latest")
    assert argv[image_idx + 1] == "claude"
    assert argv[image_idx + 2 :] == [
        "--bare",
        "-p",
        "Say hi",
        "--output-format",
        "json",
        "--permission-mode",
        "dontAsk",
        "--model",
        "claude-sonnet-4-5",
    ]


@pytest.mark.asyncio
async def test_agent_harness_codex_docker_command_and_parse(monkeypatch):
    monkeypatch.setenv("CODEX_DOCKER_IMAGE", "alpaca-codex:latest")
    monkeypatch.setenv("CODEX_API_KEY", "sk-codex")
    monkeypatch.delenv("CODEX_BIN", raising=False)
    monkeypatch.delenv("CODEX_DATA_DIR", raising=False)

    stdout = (
        json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": "first"}})
        + "\n"
        + json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": "CODEX_OK"}})
        + "\n"
        + json.dumps({"type": "turn.completed", "usage": {"input_tokens": 5, "output_tokens": 11}})
        + "\n"
    ).encode()
    mock_proc = MagicMock()
    mock_proc.returncode = 0
    mock_proc.communicate = AsyncMock(return_value=(stdout, b""))
    mock_proc.kill = MagicMock()
    mock_proc.wait = AsyncMock(return_value=0)

    with (
        patch("shutil.which", side_effect=lambda binary: None if binary == "codex" else f"/usr/local/bin/{binary}"),
        patch("asyncio.create_subprocess_exec", new_callable=AsyncMock, return_value=mock_proc) as exec_mock,
    ):
        res = await _query_harness_cli("codex", "gpt-5-codex", "Do it")

    assert res["success"] is True
    assert res["response"] == "CODEX_OK"
    assert res["tokens_generated"] == 11
    argv = list(exec_mock.await_args[0])
    assert "CODEX_API_KEY=sk-codex" in argv
    image_idx = argv.index("alpaca-codex:latest")
    assert argv[image_idx + 1] == "codex"
    assert argv[image_idx + 2 :] == [
        "exec",
        "--json",
        "--skip-git-repo-check",
        "--sandbox",
        "workspace-write",
        "--model",
        "gpt-5-codex",
        "--",
        "Do it",
    ]


@pytest.mark.asyncio
async def test_agent_harness_missing_binary_clear_error(monkeypatch):
    provider = OnlineModelProvider()
    monkeypatch.delenv("CLAUDE_DOCKER_IMAGE", raising=False)
    monkeypatch.delenv("CLAUDE_BIN", raising=False)

    with patch("shutil.which", return_value=None):
        with pytest.raises(RuntimeError, match="CLAUDE_DOCKER_IMAGE"):
            await _query_harness_cli("claude", "default", "hi")
        res = await provider.query_online_model("claude:default", prompt="hi")

    assert res["success"] is False
    assert "CLAUDE_BIN" in res["error"]
    assert "CLAUDE_DOCKER_IMAGE" in res["error"]


@pytest.mark.asyncio
async def test_agent_harness_fetch_live_models_and_configured(monkeypatch):
    monkeypatch.setenv("PI_DOCKER_IMAGE", "alpaca-pi:latest")
    monkeypatch.setenv("PI_MODELS", "pi-mini, pi-pro")
    provider = OnlineModelProvider()

    assert provider.get_configured_providers()["pi"] is True
    assert provider.get_masked_credentials()["pi"]["configured"] is True

    results = await provider.fetch_live_models(provider="pi")
    assert sorted(r["id"] for r in results) == ["pi:default", "pi:pi-mini", "pi:pi-pro"]
    assert all(r["provider"] == "pi" for r in results)


@pytest.mark.asyncio
async def test_agent_harness_test_connection_docker(monkeypatch):
    provider = OnlineModelProvider()
    monkeypatch.delenv("DEEPSEEK_BIN", raising=False)
    monkeypatch.setenv("DEEPSEEK_DOCKER_IMAGE", "alpaca-dsh:latest")

    mock_proc = MagicMock()
    mock_proc.returncode = 0
    with (
        patch("shutil.which", side_effect=lambda binary: None if binary == "dsh" else f"/usr/local/bin/{binary}"),
        patch("subprocess.run", return_value=mock_proc) as run_mock,
    ):
        res = await provider.test_connection("deepseek")

    assert res["success"] is True
    assert run_mock.call_args[0][0] == ["docker", "image", "inspect", "alpaca-dsh:latest"]
    assert "alpaca-dsh:latest" in res["message"]


def test_profile_overlay_json_booleans_switch_thinking_on(tmp_path, monkeypatch):
    """A ``.profile.json`` holds ``"thinking": true`` as a JSON boolean; it must count, or a model that
    always reasons runs on thinking-off budgets and is cut off (Inkling 2 Mini, 2026-11-24)."""
    import llm_benchmark_suite as suite

    ini = tmp_path / "models.ini"
    ini.write_text("[*]\ntemperature = 0.5\n\n[think-model--q4]\nctx-size = 8192\n")
    (tmp_path / "think-model--q4.profile.json").write_text(json.dumps({"thinking": True, "cache-reuse": 256}))
    (tmp_path / "plain-model--q4.profile.json").write_text(json.dumps({"thinking": False}))
    monkeypatch.setenv("MODELS_INI_PATH", str(ini))

    assert suite._effective_thinking("think-model:q4") is True
    assert suite._model_profile_get("think-model:q4", "cache-reuse") == "256"
    test = {"num_predict": 500, "reasoning_estimate": 2048}
    assert suite._test_num_predict(test, "think-model:q4") == 500 + 2 * 2048
    assert suite._effective_thinking("plain-model:q4") is False
    assert suite._test_num_predict(test, "plain-model:q4") == 500


def test_usable_chat_model_filter_excludes_non_chat_models():
    """Audio/TTS/image/embedding/guard/LoRA/GGUF/deprecated entries must not pollute chat catalogs."""
    blocked = [
        "whisper-large-v3-turbo",
        "canopylabs/orpheus-v1-english",
        "meta-llama/llama-prompt-guard-2-86m",
        "openai/gpt-oss-safeguard-20b",
        "gemini-2.5-flash-preview-tts",
        "gemini-3-pro-image-preview",
        "nano-banana-pro-preview",
        "lyria-3.5",
        "gemini-3.5-transcribe",
        "gemini-robotics-er-2-preview",
        "deep-research-preview-04-2026",
        "@cf/meta/llama-guard-3-8b",
        "@cf/mistral/mistral-7b-instruct-v0.2-lora",
        "prism-ml/Ternary-Bonsai-2.5-27B-GGUF",
        "text-embedding-3-large",
        "grok-imagine-video-1.5",
    ]
    for mid in blocked:
        assert OnlineModelProvider._is_usable_chat_model(mid) is False, f"{mid} should be filtered"

    allowed = [
        "qwen/qwen3.8-27b",
        "openai/gpt-oss-120b",
        "gemini-2.5-flash",
        "gemma-4-26b-a4b-it",
        "@cf/openai/gpt-oss-20b",
        "@cf/meta/llama-4-scout-17b-16e-instruct",
        "cline-pass/deepseek-v4.1-flash",
        "mimo-v2.6-flash-free",
    ]
    for mid in allowed:
        assert OnlineModelProvider._is_usable_chat_model(mid) is True, f"{mid} should be allowed"

    assert OnlineModelProvider._is_usable_chat_model("foo", status="deprecated") is False
    assert OnlineModelProvider._is_usable_chat_model("foo", model_type="video") is False
    assert OnlineModelProvider._is_usable_chat_model("foo", architecture={"output_modalities": ["image"]}) is False
    assert OnlineModelProvider._is_usable_chat_model("foo", active=False) is False


@pytest.mark.asyncio
async def test_cline_pass_discovery_merges_live_subscription_models_and_drops_unusable():
    """ClinePass merges active cline-pass/* subscription models first and drops broken :free/@preset entries."""
    provider = OnlineModelProvider()
    provider.cline_api_key = "test-key"

    api_resp = MagicMock(status_code=200)
    api_resp.json.return_value = {
        "data": [
            {"id": "inclusionai/ling-3.2-flash:free"},
            {"id": "@preset/cline-new27-20261022-opus55"},
            {"id": "anthropic/claude-sonnet-4-6"},
        ]
    }
    models_dev_resp = MagicMock(status_code=200)
    models_dev_resp.json.return_value = {
        "cline-pass": {
            "models": {
                "cline-pass/deepseek-v4.1-flash": {
                    "name": "DeepSeek V4.1 Flash",
                    "reasoning": True,
                    "limit": {"context": 1000000},
                    "modalities": {"input": ["text"], "output": ["text"]},
                },
                "cline-pass/mimo-v2.5": {
                    "name": "MiMo V2.5",
                    "status": "deprecated",
                    "modalities": {"input": ["text"], "output": ["text"]},
                },
            }
        }
    }

    async def fake_get(self_client, url, **kwargs):
        if "models.dev" in url:
            return models_dev_resp
        return api_resp

    with patch("httpx.AsyncClient.get", new=fake_get):
        all_models = await provider.fetch_live_models(provider="cline_pass", free_only=False)
        free_models = await provider.fetch_live_models(provider="cline_pass", free_only=True)

    ids = [m["id"] for m in all_models]
    assert ids == ["cline_pass:cline-pass/deepseek-v4.1-flash"]
    assert all_models[0]["free"] is True
    assert all_models[0]["context_length"] == 1000000
    # Pay-as-you-go Cline API, deprecated, broken :free, and @preset entries must all be excluded
    assert "cline_pass:anthropic/claude-sonnet-4-6" not in ids
    assert "cline_pass:cline-pass/mimo-v2.5" not in ids
    assert "cline_pass:inclusionai/ling-3.2-flash:free" not in ids
    assert "cline_pass:@preset/cline-new27-20261022-opus55" not in ids
    # Free-only filter returns subscription-included models
    assert [m["id"] for m in free_models] == ["cline_pass:cline-pass/deepseek-v4.1-flash"]


@pytest.mark.asyncio
async def test_huggingface_discovery_uses_live_router_models():
    """Hugging Face discovery queries the live HF Router instead of unhosted raw Hub GGUFs."""
    provider = OnlineModelProvider()
    provider.huggingface_token = "hf_test"

    router_resp = MagicMock(status_code=200)
    router_resp.json.return_value = {
        "data": [
            {
                "id": "Qwen/Qwen3.8-27B",
                "architecture": {"output_modalities": ["text"]},
                "providers": [{"provider": "cerebras", "status": "live", "context_length": 131072}],
            },
            {
                "id": "offline/dead-model",
                "architecture": {"output_modalities": ["text"]},
                "providers": [{"provider": "deepinfra", "status": "staging"}],
            },
            {
                "id": "someone/image-gen-only",
                "architecture": {"output_modalities": ["image"]},
                "providers": [{"provider": "fal-ai", "status": "live"}],
            },
        ]
    }
    seen_urls = []

    async def fake_get(self_client, url, **kwargs):
        seen_urls.append(url)
        return router_resp

    with patch("httpx.AsyncClient.get", new=fake_get):
        models = await provider.fetch_live_models(provider="huggingface")

    assert any("router.huggingface.co/v1/models" in u for u in seen_urls)
    assert [m["id"] for m in models] == ["huggingface:Qwen/Qwen3.8-27B"]
    assert models[0]["context_length"] == 131072


@pytest.mark.asyncio
async def test_cloudflare_handles_openai_choices_envelope_and_paid_flag():
    """Newer Cloudflare models return result.choices[0].message and publish require_workers_paid."""
    provider = OnlineModelProvider()
    provider.cloudflare_account_id = "acc-1"
    provider.cloudflare_api_token = "tok-1"

    cf_list_resp = MagicMock(status_code=200)
    cf_list_resp.json.return_value = {
        "result": [
            {
                "name": "@cf/openai/gpt-oss-20b",
                "properties": [
                    {"property_id": "context_window", "value": "128000"},
                    {"property_id": "reasoning", "value": "true"},
                ],
            },
            {
                "name": "@cf/zai-org/glm-5.3",
                "properties": [
                    {"property_id": "require_workers_paid", "value": "true"},
                    {"property_id": "context_window", "value": "1048576"},
                ],
            },
            {"name": "@cf/meta/llama-guard-3-8b", "properties": []},
            {"name": "@cf/mistral/mistral-7b-instruct-v0.2-lora", "properties": []},
        ]
    }
    with patch("httpx.AsyncClient.get", new_callable=AsyncMock, return_value=cf_list_resp):
        all_cf = await provider.fetch_live_models(provider="cloudflare", free_only=False)
        free_cf = await provider.fetch_live_models(provider="cloudflare", free_only=True)

    assert [m["id"] for m in all_cf] == ["cloudflare:@cf/openai/gpt-oss-20b", "cloudflare:@cf/zai-org/glm-5.3"]
    assert all_cf[0]["free"] is True and all_cf[0]["reasoning"] is True
    assert all_cf[1]["free"] is False and all_cf[1]["context_length"] == 1048576
    assert [m["id"] for m in free_cf] == ["cloudflare:@cf/openai/gpt-oss-20b"]

    # Inference with OpenAI-compatible result.choices envelope
    cf_chat_resp = MagicMock(status_code=200)
    cf_chat_resp.headers = {"content-type": "application/json"}
    cf_chat_resp.text = '{"result":{"choices":[{"finish_reason":"stop","message":{"content":"OK","reasoning_content":"step"}}],"usage":{"completion_tokens":5}},"success":true}'
    cf_chat_resp.json.return_value = {
        "success": True,
        "result": {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": "OK", "reasoning_content": "step"},
                }
            ],
            "usage": {"completion_tokens": 5},
        },
    }
    with patch("httpx.AsyncClient.post", new_callable=AsyncMock, return_value=cf_chat_resp):
        res = await provider.query_online_model("cloudflare:@cf/openai/gpt-oss-20b", prompt="Reply OK")

    assert res["success"] is True
    assert res["response"] == "OK"
    assert res["thinking"] == "step"
    assert res["tokens_generated"] == 5


@pytest.mark.asyncio
async def test_opencode_zen_expired_key_falls_back_to_public_free_chat_models():
    """An expired Zen key returns 401; discovery must still surface free chat models and drop video/embedding."""
    provider = OnlineModelProvider()
    provider.opencode_zen_base_url = "https://opencode.ai/zen/v1"
    provider.opencode_zen_api_key = "sk-expired"

    resp_401 = MagicMock(status_code=401)
    resp_pub = MagicMock(status_code=200)
    resp_pub.json.return_value = {
        "data": [
            {"id": "mimo-v2.6-flash-free", "type": "chat", "name": "MiMo Free"},
            {"id": "claude-opus-5", "type": "chat", "name": "Claude Opus 5"},
            {"id": "grok-imagine-video-1.5", "type": "video", "name": "Grok Video"},
            {"id": "jev-1.13-free", "type": "decision", "name": "Jev Free"},
        ]
    }

    async def fake_get(self_client, url, headers=None, **kwargs):
        if headers and "Authorization" in headers:
            return resp_401
        return resp_pub

    with patch("httpx.AsyncClient.get", new=fake_get):
        models = await provider.fetch_live_models(provider="opencode_zen", free_only=False)

    assert [m["id"] for m in models] == ["opencode:opencode/mimo-v2.6-flash-free"]
