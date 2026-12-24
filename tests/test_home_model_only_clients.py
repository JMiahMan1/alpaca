"""Background work never pushes the household's model off the cards, whoever left the request behind."""

from __future__ import annotations

import types

import pytest
from fastapi import HTTPException

from curator.harness import CommandResult, OpenCodeClient
from tests.test_two_cards import proxy


@pytest.mark.parametrize("client, model, engine, refused", [
    ("alpaca-curator", "other:latest", "main", True),
    ("alpaca-curator", "other:latest", "prism", True),
    ("alpaca-curator", "home", "main", False),
    ("alpaca-curator", "eyes:latest", "vision", False),
    ("alpaca-web", "other:latest", "main", False),
])
def test_only_the_household_model_or_the_eyes(monkeypatch, client, model, engine, refused):
    monkeypatch.setattr(proxy, "HOME_MODEL", "home")
    monkeypatch.setattr(proxy, "is_prompt_keeper_request", lambda _request: False)
    request = types.SimpleNamespace(state=types.SimpleNamespace(client_host=client), headers={})
    proxy.resolve_request_priority(request, {})
    if not refused:
        proxy._refuse_to_displace_the_home_model(model, engine)
        return
    with pytest.raises(HTTPException) as told:
        proxy._refuse_to_displace_the_home_model(model, engine)
    assert told.value.status_code == 403 and "home" in told.value.detail


@pytest.mark.asyncio
async def test_it_is_refused_before_anything_is_loaded(monkeypatch):
    monkeypatch.setattr(proxy, "HOME_MODEL", "home")

    async def resolved(_name, reload=False):
        return {"backend_model": "other", "engine": "main", "entry": {"status": {"value": "unloaded"}}}

    monkeypatch.setattr(proxy, "resolve_router_model", resolved)
    token = proxy._CURRENT_CLIENT_HOST.set("alpaca-curator")
    try:
        with pytest.raises(HTTPException) as told:
            await proxy.ensure_model("other")
        assert told.value.status_code == 403
    finally:
        proxy._CURRENT_CLIENT_HOST.reset(token)


def test_all_sessions_are_listed_and_not_only_the_newest_fifty():
    asked = []

    def runner(argv, **_kwargs):
        asked.append(argv[-1])
        return CommandResult(argv, 0, '{"data": []}', "")

    assert OpenCodeClient(runner=runner).list_sessions(cwd=".") == []
    assert "limit=" in asked[0]
