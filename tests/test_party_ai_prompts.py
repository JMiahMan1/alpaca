"""Live AI prompt generation for Parable Party (Alpaca proxy chat path)."""

from __future__ import annotations

import io
import json
import urllib.error
import urllib.request

import pytest

from arcade import party


class _Reply(io.BytesIO):
    """Minimal urlopen context manager around a JSON body."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _reply(content: str) -> _Reply:
    body = {"choices": [{"message": {"content": content}}]}
    return _Reply(json.dumps(body).encode("utf-8"))


GOOD = {
    "prompt": "When the potluck line stalled, ______.",
    "decoy": "Someone brought a second dessert",
    "bot_answers": ["Aunt Ruthie's casserole", "Aunt Ruthie's casserole", "Three kinds of Jell-O", "The youth group"],
    "scripture_note": "1 Corinthians 14:40 - Let all things be done decently and in order.",
    "announcer": "Potluck panic! Fill in the blank!",
}


def test_ai_prompt_kinds_cover_the_base_schema_rounds():
    assert set(party.AI_PROMPT_KINDS) == {
        "blank_o_matic",
        "survey_says",
        "parable_remix",
        "bible_bios",
        "hymn_remix",
        "church_bulletin",
    }
    assert set(party._AI_PROMPT_GUIDANCE) == set(party.AI_PROMPT_KINDS)


def test_generate_ai_prompt_sends_structured_request_and_cleans_reply(monkeypatch):
    monkeypatch.setenv("PARTY_LLM_MODEL", "")
    monkeypatch.setenv("PROXY_HOME_MODEL", "home-chat:q4")
    monkeypatch.setenv("PARTY_LLM_TIMEOUT_S", "12")
    monkeypatch.setenv("PARTY_LLM_ATTEMPTS", "1")
    seen = {}

    def fake_urlopen(req, timeout=None):
        seen["request"] = req
        seen["timeout"] = timeout
        content = "<think>planning</think>\n```json\n" + json.dumps(GOOD) + "\n```"
        return _reply(content)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    item = party._generate_ai_prompt("blank_o_matic")

    assert item is not None
    req = seen["request"]
    assert req.full_url == f"{party.PROXY_URL}/v1/chat/completions"
    assert req.get_header("X-request-source") == "arcade/party"
    assert seen["timeout"] == 12.0
    body = json.loads(req.data)
    assert body["model"] == "home-chat:q4"
    assert body["stream"] is False
    assert body["think"] is False
    assert body["response_format"] == {"type": "json_object"}
    assert len(body["messages"]) == 2
    assert item["kind"] == "blank_o_matic"
    assert item["id"].startswith("ai_")
    assert item["prompt"] == GOOD["prompt"]
    assert item["bot_answers"] == ["Aunt Ruthie's casserole", "Three kinds of Jell-O", "The youth group"]
    assert item["announcer"] == GOOD["announcer"]


def test_generate_ai_prompt_skips_cleanly_when_no_model_is_configured(monkeypatch):
    monkeypatch.setenv("PARTY_LLM_MODEL", "")
    monkeypatch.setenv("PROXY_HOME_MODEL", "")
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: pytest.fail("should not call the proxy"))
    assert party._generate_ai_prompt("bible_bios") is None


def test_llm_model_ignores_default_literal_and_prefers_explicit_model(monkeypatch):
    monkeypatch.setenv("PARTY_LLM_MODEL", "default")
    monkeypatch.setenv("PROXY_HOME_MODEL", "home:q4")
    assert party._party_llm_model() == "home:q4"
    monkeypatch.setenv("PARTY_LLM_MODEL", "party:q4")
    assert party._party_llm_model() == "party:q4"


def test_survey_says_and_blank_normalization_rules():
    survey = party._ai_prompt_item(
        "survey_says",
        json.dumps({
            "prompt": "What is the best church potluck dish?",
            "decoy": "Funeral potatoes",
            "bot_answers": ["Funeral potatoes", "Funeral Potatoes", "Jell-O"],
            "scripture_note": "",
            "announcer": "",
        }),
    )
    assert survey is not None
    assert survey["prompt"] == "WE ASKED 100 KIDS: What is the best church potluck dish?"
    assert survey["bot_answers"] == ["Jell-O"]
    assert survey["announcer"].startswith("Survey Says")
    assert survey["scripture_note"]

    blank = party._ai_prompt_item(
        "blank_o_matic",
        json.dumps({"prompt": "Noah's ark had one rule for the giraffes __", "decoy": "Duck", "bot_answers": ["Stand up"]}),
    )
    assert blank is not None
    assert "______" in blank["prompt"]
    assert "______" not in blank["announcer"]


def test_generate_ai_prompt_retries_after_bad_reply(monkeypatch):
    monkeypatch.setenv("PARTY_LLM_MODEL", "test-model")
    monkeypatch.setenv("PARTY_LLM_ATTEMPTS", "2")
    monkeypatch.setattr(party.time, "sleep", lambda _seconds: None)
    replies = iter(["not json at all", json.dumps(GOOD)])
    calls = {"n": 0}

    def fake_urlopen(req, timeout=None):
        calls["n"] += 1
        return _reply(next(replies))

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    item = party._generate_ai_prompt("parable_remix")
    assert item is not None
    assert calls["n"] == 2


def test_generate_ai_prompt_returns_none_after_http_errors_and_rejects_race_kinds(monkeypatch):
    monkeypatch.setenv("PARTY_LLM_MODEL", "test-model")
    monkeypatch.setenv("PARTY_LLM_ATTEMPTS", "2")
    monkeypatch.setattr(party.time, "sleep", lambda _seconds: None)
    calls = {"n": 0}

    def fail(req, timeout=None):
        calls["n"] += 1
        raise urllib.error.HTTPError(req.full_url, 503, "busy", {}, io.BytesIO(b"busy"))

    monkeypatch.setattr(urllib.request, "urlopen", fail)
    assert party._generate_ai_prompt("hymn_remix") is None
    assert calls["n"] == 2
    assert party._generate_ai_prompt("quick_draw") is None
    assert calls["n"] == 2
