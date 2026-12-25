"""Every address the Curator page asks for must be one the web app passes on.

The ratings page was live for a day and only ever said "unknown curator endpoint": its own tests
gave it made-up answers, so nobody noticed that the web app refused the request.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from web import app as web

PAGES = Path(web.__file__).parent / "static" / "js"
_CALL = re.compile(r"""(?:getJson|postJson)\(\s*(['`])(.+?)\1|/api/curator/([a-z][^'`"\s]*)""")


def _addresses() -> set[str]:
    found = set()
    for script in PAGES.glob("curator*.js"):
        for _, called, fetched in _CALL.findall(script.read_text()):
            address = re.sub(r"\$\{[^}]*\}", "x1", called or fetched).split("?")[0]
            found.add(address)
    return found


def test_the_page_is_read():
    assert {"models/ratings", "jobs/x1/cancel", "routes/x1/probe"} <= _addresses()


@pytest.mark.parametrize("address", sorted(_addresses()))
def test_the_web_app_passes_it_on(address):
    rules = (web._CURATOR_GET, web._CURATOR_POST, web._CURATOR_PATCH, web._CURATOR_DELETE, web._CURATOR_ROUTE_PROBE)
    assert any(rule.match(address) for rule in rules), f"the page asks for {address}, which the web app refuses"


def test_the_ratings_get_the_chosen_period(monkeypatch):
    asked = {}

    class Answer:
        status_code, content, headers, text = 200, b"{}", {"content-type": "application/json"}, "{}"

        def json(self):
            return {}

    def get(url, *, params=None, **_):
        asked.update(url=url, params=params)
        return Answer()

    monkeypatch.setattr(web.httpx, "get", get)
    answer = web.app.test_client().get("/api/curator/models/ratings?period=7&kind=../jobs")
    assert answer.status_code == 200
    assert asked["url"].endswith("/api/models/ratings")
    assert asked["params"] == {"period": "7"}
