"""The dashboard's relay to the alpaca-curator service: allowlist, token, errors."""

from unittest.mock import patch

import httpx
import pytest

import web.app as web_app
from web.app import app


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


class _Resp:
    def __init__(self, status=200, body=None, json_ok=True):
        self.status_code = status
        self._body = body if body is not None else {"ok": True}
        self._json_ok = json_ok

    def json(self):
        if not self._json_ok:
            raise ValueError("not json")
        return self._body


def test_reads_are_relayed_to_the_curator_api(client, monkeypatch):
    monkeypatch.setattr(web_app, "CURATOR_URL", "http://curator.test:11436")
    monkeypatch.setattr(web_app, "CURATOR_TOKEN", "")
    with patch("web.app.httpx.get", return_value=_Resp(body={"count": 0, "routes": []})) as get:
        res = client.get("/api/curator/route-health")
    assert res.status_code == 200
    assert res.get_json() == {"count": 0, "routes": []}
    assert get.call_args.args[0] == "http://curator.test:11436/api/route-health"
    assert get.call_args.kwargs["headers"] == {}


def test_health_maps_to_the_service_root_and_events_keep_after(client, monkeypatch):
    monkeypatch.setattr(web_app, "CURATOR_URL", "http://curator.test:11436")
    with patch("web.app.httpx.get", return_value=_Resp()) as get:
        client.get("/api/curator/health")
        assert get.call_args.args[0] == "http://curator.test:11436/health"
        client.get("/api/curator/jobs/job_abc/events?after=7")
        assert get.call_args.args[0] == "http://curator.test:11436/api/jobs/job_abc/events"
        assert get.call_args.kwargs["params"] == {"after": "7"}


def test_the_token_is_forwarded_and_posts_carry_the_body(client, monkeypatch):
    monkeypatch.setattr(web_app, "CURATOR_URL", "http://curator.test:11436")
    monkeypatch.setattr(web_app, "CURATOR_TOKEN", "s3cret")
    with patch("web.app.httpx.post", return_value=_Resp(body={"ranked": []})) as post:
        res = client.post("/api/curator/curate", json={"kind": "backend_agentic"})
    assert res.status_code == 200
    assert post.call_args.kwargs["headers"] == {"Authorization": "Bearer s3cret"}
    assert post.call_args.kwargs["json"] == {"kind": "backend_agentic"}


def test_unknown_paths_and_wrong_methods_are_refused(client):
    with patch("web.app.httpx.get") as get, patch("web.app.httpx.post") as post:
        assert client.get("/api/curator/admin/secrets").status_code == 404
        assert client.get("/api/curator/curate").status_code == 404
        assert client.post("/api/curator/jobs").status_code == 404
        assert client.get("/api/curator/jobs/../../etc").status_code == 404
    get.assert_not_called()
    post.assert_not_called()


def test_an_unreachable_curator_is_a_502_and_status_passes_through(client):
    with patch("web.app.httpx.get", side_effect=httpx.ConnectError("down")):
        res = client.get("/api/curator/jobs")
    assert res.status_code == 502
    assert res.get_json()["error"] == "curator service unreachable"
    with patch("web.app.httpx.get", return_value=_Resp(status=404, body={"detail": "no such job"})):
        res = client.get("/api/curator/jobs/job_x")
    assert res.status_code == 404
    with patch("web.app.httpx.get", return_value=_Resp(status=500, json_ok=False)):
        res = client.get("/api/curator/routes")
    assert res.status_code == 500
    assert "non-JSON" in res.get_json()["error"]
