"""Request Monitor: the list serves summaries, the full text is fetched per request.

Two hundred completed entries carry their whole prompt (tens of kilobytes each), so the list
endpoint returned 13.7 MB and the monitor on a phone never finished downloading it. These tests
pin the shape that fixes it: rows get a bounded preview, and the prompt/response only travel
when a request is opened.
"""

from __future__ import annotations

import json
from collections import deque
from unittest.mock import MagicMock, patch

import pytest

from web.app import app

PROXY_URL = "http://proxy-test"
PROMPT_CHARS = 42_000
COMPLETED_COUNT = 200


def _completed_entry(index: int, prompt: str | None = None) -> dict:
    request_id = f"req-{index:03d}"
    if prompt is None:
        prompt = f"Report {index}: " + ("lorem ipsum dolor sit amet " * (PROMPT_CHARS // 27 + 1))[:PROMPT_CHARS]
    return {
        "request_id": request_id,
        "model": f"model-{index % 7}",
        "type": "chat",
        "request_source": "dashboard",
        "client_ip": "192.168.2.10",
        "client_host": "laptop",
        "started_at": 1_700_000_000 + index,
        "completed_at": 1_700_000_100 + index,
        "duration_seconds": 12.5,
        "ttft_seconds": 0.4,
        "tps": 21.3,
        "prompt_tokens": 900,
        "completion_tokens": 120,
        "prompt": prompt,
        "response": "A long answer. " * 500,
        "thinking": "Deliberating. " * 500,
        "success": True,
    }


def _proxy_payload(entries: list[dict]) -> dict:
    return {
        "active_requests": [],
        "completed_requests": entries,
        "queued_requests": [],
        "server_context": {"host_ips": ["192.168.2.43"], "external_ip": "203.0.113.9"},
    }


def _response(status_code: int, payload: dict | None = None) -> MagicMock:
    response = MagicMock(status_code=status_code)
    response.json.return_value = payload if payload is not None else {}
    return response


@pytest.fixture
def client(monkeypatch):
    import online_providers as online

    monkeypatch.setattr(online, "_active_online_requests", {})
    monkeypatch.setattr(online, "_completed_online_requests", deque(maxlen=50))
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client


def _serve(client, entries: list[dict], query: str = "", resubmit: dict | None = None):
    """GET /api/requests with a proxy that answers with these completed entries."""
    payload = _proxy_payload(entries)

    def fake_get(url, *args, **kwargs):
        if url.endswith("/admin/requests"):
            return _response(200, payload)
        if "/admin/resubmit/" in url:
            if resubmit is None:
                return _response(404, {"error": "not found"})
            request_id = url.rsplit("/", 1)[-1]
            return _response(200, {**resubmit, "request_id": request_id})
        raise AssertionError(f"unexpected proxy GET {url}")

    with (
        patch("web.app._find_proxy_url", return_value=PROXY_URL),
        patch("httpx.Client.get", side_effect=fake_get),
    ):
        return client.get(f"/api/requests{query}")


def test_list_serves_summaries_bounded_in_size(client):
    entries = [_completed_entry(i) for i in range(COMPLETED_COUNT)]

    response = _serve(client, entries)

    assert response.status_code == 200
    # The whole point: a phone must be able to download this while polling.
    assert len(response.data) < 300 * 1024
    body = response.get_json()
    assert body["completed_total"] == COMPLETED_COUNT
    assert len(body["completed_requests"]) == 50  # default limit
    for entry in body["completed_requests"]:
        assert "prompt" not in entry
        assert "response" not in entry
        assert "thinking" not in entry
        assert len(entry["prompt_preview"]) <= 280
        assert entry["prompt_preview"].startswith("Report ")
        # The fields a row draws are still there.
        for field in ("request_id", "model", "type", "request_source", "started_at",
                      "completed_at", "duration_seconds", "ttft_seconds", "tps",
                      "prompt_tokens", "completion_tokens"):
            assert field in entry
    assert body["server_context"]["host_ips"] == ["192.168.2.43"]


def test_limit_selects_the_newest_completed_requests(client):
    entries = [_completed_entry(i) for i in range(COMPLETED_COUNT)]

    response = _serve(client, entries, "?limit=10")

    assert response.status_code == 200
    body = response.get_json()
    assert len(body["completed_requests"]) == 10
    assert [e["request_id"] for e in body["completed_requests"]] == [f"req-{i:03d}" for i in range(190, 200)]
    assert body["completed_total"] == COMPLETED_COUNT


def test_limit_is_clamped(client):
    entries = [_completed_entry(i) for i in range(5)]

    assert len(_serve(client, entries, "?limit=0").get_json()["completed_requests"]) == 1
    assert len(_serve(client, entries, "?limit=9999").get_json()["completed_requests"]) == 5
    # A non-number falls back to the default rather than 500ing the monitor.
    assert len(_serve(client, entries, "?limit=abc").get_json()["completed_requests"]) == 5


def test_search_matches_text_only_inside_a_full_prompt(client):
    hidden = _completed_entry(7)
    # The needle sits far past the 280-character preview, so only a server-side
    # search of the whole prompt can find this request.
    hidden["prompt"] = "filler " * 5_000 + "needleword appears late " + "tail " * 100
    entries = [_completed_entry(i) for i in range(20)] + [hidden]

    body = _serve(client, entries, "?q=needleword").get_json()

    assert [e["request_id"] for e in body["completed_requests"]] == ["req-007"]
    assert body["completed_total"] == 1
    assert "needleword" not in body["completed_requests"][0]["prompt_preview"]


def test_search_still_matches_model_and_source(client):
    entries = [_completed_entry(i) for i in range(10)]

    # Entries 3 and 10 name model-3; only 0-9 are served here.
    assert _serve(client, entries, "?q=MODEL-3").get_json()["completed_total"] == 1
    assert _serve(client, entries, "?q=dashboard").get_json()["completed_total"] == 10
    assert _serve(client, entries, "?q=nothing-like-this").get_json()["completed_total"] == 0


def test_detail_returns_the_full_prompt_and_response(client):
    entries = [_completed_entry(i) for i in range(3)]
    entries[1]["prompt"] = "x" * PROMPT_CHARS

    response = _serve(client, entries)
    assert response.status_code == 200

    def fake_get(url, *args, **kwargs):
        if url.endswith("/admin/requests"):
            return _response(200, _proxy_payload(entries))
        return _response(404, {"error": "not found"})

    with (
        patch("web.app._find_proxy_url", return_value=PROXY_URL),
        patch("httpx.Client.get", side_effect=fake_get),
    ):
        detail = client.get("/api/requests/req-001")

    assert detail.status_code == 200
    body = detail.get_json()
    assert body["request_id"] == "req-001"
    assert body["prompt"] == "x" * PROMPT_CHARS
    assert body["response"].startswith("A long answer.")


def test_detail_redacts_credentials(client):
    entries = [_completed_entry(0)]
    entries[0]["prompt"] = 'Use password = "abcdef123456" and sk-' + "A" * 32

    def fake_get(url, *args, **kwargs):
        if url.endswith("/admin/requests"):
            return _response(200, _proxy_payload(entries))
        return _response(404, {"error": "not found"})

    with (
        patch("web.app._find_proxy_url", return_value=PROXY_URL),
        patch("httpx.Client.get", side_effect=fake_get),
    ):
        body = client.get("/api/requests/req-000").get_json()

    assert "abcdef123456" not in body["prompt"]
    assert "sk-" + "A" * 32 not in body["prompt"]
    assert "[REDACTED]" in body["prompt"]


def test_detail_falls_back_to_the_resubmit_record(client):
    replay = {"type": "chat", "model": "model-0", "prompt": "the replay prompt", "started_at": 1}
    entries: list[dict] = []

    response = _serve(client, entries, resubmit=replay)
    assert response.status_code == 200

    def fake_get(url, *args, **kwargs):
        if url.endswith("/admin/requests"):
            return _response(200, _proxy_payload([]))
        return _response(200, replay)

    with (
        patch("web.app._find_proxy_url", return_value=PROXY_URL),
        patch("httpx.Client.get", side_effect=fake_get),
    ):
        body = client.get("/api/requests/gone-from-list").get_json()

    assert body["request_id"] == "gone-from-list"
    assert body["prompt"] == "the replay prompt"


def test_unknown_request_is_404(client):
    def fake_get(url, *args, **kwargs):
        if url.endswith("/admin/requests"):
            return _response(200, _proxy_payload([]))
        return _response(404, {"error": "not found"})

    with (
        patch("web.app._find_proxy_url", return_value=PROXY_URL),
        patch("httpx.Client.get", side_effect=fake_get),
    ):
        response = client.get("/api/requests/does-not-exist")

    assert response.status_code == 404
    assert response.get_json()["error"] == "Request not found"


def test_image_entries_keep_a_count_but_not_the_payload(client):
    entry = _completed_entry(0)
    entry["type"] = "image_generation"
    entry["images"] = [{"type": "b64", "data": "A" * 1000}, {"type": "b64", "data": "B" * 1000}]

    body = _serve(client, [entry]).get_json()
    row = body["completed_requests"][0]

    assert "images" not in row
    assert row["image_count"] == 2


def test_payload_is_json_serialisable_after_summarising(client):
    # A summary must not smuggle in a non-JSON value through the pass-through fields.
    body = _serve(client, [_completed_entry(0)]).get_json()
    json.dumps(body)
