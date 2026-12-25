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
        assert client.post("/api/curator/jobs/../x/cancel").status_code == 404
        assert client.post("/api/curator/jobs/abc/delete").status_code == 404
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


def test_track_record_is_relayed(client, monkeypatch):
    monkeypatch.setattr(web_app, "CURATOR_URL", "http://curator.test:11436")
    monkeypatch.setattr(web_app, "CURATOR_TOKEN", "")
    with patch("web.app.httpx.get", return_value=_Resp(body={"wins": 3, "losses": 1})) as get:
        res = client.get("/api/curator/track-record")
    assert res.status_code == 200
    assert res.get_json() == {"wins": 3, "losses": 1}
    assert get.call_args.args[0] == "http://curator.test:11436/api/track-record"


def test_jobs_forwards_a_numeric_limit_and_ignores_anything_else(client, monkeypatch):
    monkeypatch.setattr(web_app, "CURATOR_URL", "http://curator.test:11436")
    with patch("web.app.httpx.get", return_value=_Resp()) as get:
        client.get("/api/curator/jobs?limit=50")
        assert get.call_args.kwargs["params"] == {"limit": "50"}
        client.get("/api/curator/jobs?after=7&limit=50")
        assert get.call_args.kwargs["params"] == {"after": "7", "limit": "50"}
        client.get("/api/curator/jobs?limit=abc")
        assert get.call_args.kwargs["params"] is None


def test_job_cancel_and_review_are_relayed_with_their_body(client, monkeypatch):
    monkeypatch.setattr(web_app, "CURATOR_URL", "http://curator.test:11436")
    monkeypatch.setattr(web_app, "CURATOR_TOKEN", "")
    with patch("web.app.httpx.post", return_value=_Resp(body={"cancelled": True})) as post:
        res = client.post("/api/curator/jobs/job_42/cancel", json={"reason": "superseded"})
    assert res.status_code == 200
    assert res.get_json() == {"cancelled": True}
    assert post.call_args.args[0] == "http://curator.test:11436/api/jobs/job_42/cancel"
    assert post.call_args.kwargs["json"] == {"reason": "superseded"}
    with patch("web.app.httpx.post", return_value=_Resp(body={"reviewed": True})) as post:
        res = client.post("/api/curator/jobs/job_42/review", json={"verdict": "keep"})
    assert res.status_code == 200
    assert post.call_args.args[0] == "http://curator.test:11436/api/jobs/job_42/review"
    assert post.call_args.kwargs["json"] == {"verdict": "keep"}


def test_continue_is_relayed_with_its_body(client, monkeypatch):
    monkeypatch.setattr(web_app, "CURATOR_URL", "http://curator.test:11436")
    monkeypatch.setattr(web_app, "CURATOR_TOKEN", "")
    with patch("web.app.httpx.post", return_value=_Resp(body={"job_id": "job_43", "existing": False})) as post:
        res = client.post("/api/curator/jobs/job_42/continue", json={})
    assert res.status_code == 200
    assert res.get_json() == {"job_id": "job_43", "existing": False}
    assert post.call_args.args[0] == "http://curator.test:11436/api/jobs/job_42/continue"
    assert post.call_args.kwargs["json"] == {}
    # No body at all: the endpoint accepts it, so the relay forwards the empty object.
    with patch("web.app.httpx.post", return_value=_Resp(body={"job_id": "job_43", "existing": True})) as post:
        res = client.post("/api/curator/jobs/job_42/continue")
    assert res.status_code == 200
    assert post.call_args.kwargs["json"] == {}


def test_continue_refuses_path_traversal(client):
    with patch("web.app.httpx.post") as post:
        assert client.post("/api/curator/jobs/../x/continue").status_code == 404
        assert client.post("/api/curator/jobs/job_42/continue/extra").status_code == 404
    post.assert_not_called()


def test_ai_review_is_relayed_with_90s_timeout(client, monkeypatch):
    monkeypatch.setattr(web_app, "CURATOR_URL", "http://curator.test:11436")
    monkeypatch.setattr(web_app, "CURATOR_TOKEN", "")
    with patch("web.app.httpx.post", return_value=_Resp(body={"status": "fixup_queued", "round": 1})) as post:
        res = client.post("/api/curator/jobs/job_42/ai-review", json={"auto_fixup": True})
    assert res.status_code == 200
    assert res.get_json() == {"status": "fixup_queued", "round": 1}
    assert post.call_args.args[0] == "http://curator.test:11436/api/jobs/job_42/ai-review"
    assert post.call_args.kwargs["json"] == {"auto_fixup": True}
    assert post.call_args.kwargs["timeout"] == 90.0


def test_reconcile_pushed_is_relayed_with_30s_timeout(client, monkeypatch):
    monkeypatch.setattr(web_app, "CURATOR_URL", "http://curator.test:11436")
    monkeypatch.setattr(web_app, "CURATOR_TOKEN", "")
    with patch("web.app.httpx.post", return_value=_Resp(body={"reconciled": 2, "checked": 3, "jobs": []})) as post:
        res = client.post("/api/curator/jobs/reconcile-pushed", json={})
    assert res.status_code == 200
    assert res.get_json() == {"reconciled": 2, "checked": 3, "jobs": []}
    assert post.call_args.args[0] == "http://curator.test:11436/api/jobs/reconcile-pushed"
    assert post.call_args.kwargs["timeout"] == 30.0


def test_provider_status_is_relayed(client, monkeypatch):
    monkeypatch.setattr(web_app, "CURATOR_URL", "http://curator.test:11436")
    monkeypatch.setattr(web_app, "CURATOR_TOKEN", "")
    with patch("web.app.httpx.get", return_value=_Resp(body={"count": 1, "providers": []})) as get:
        res = client.get("/api/curator/provider-status")
    assert res.status_code == 200
    assert res.get_json() == {"count": 1, "providers": []}
    assert get.call_args.args[0] == "http://curator.test:11436/api/provider-status"


def test_probes_run_is_relayed_with_its_body(client, monkeypatch):
    monkeypatch.setattr(web_app, "CURATOR_URL", "http://curator.test:11436")
    monkeypatch.setattr(web_app, "CURATOR_TOKEN", "")
    with patch("web.app.httpx.post", return_value=_Resp(body={"probed": 2})) as post:
        res = client.post("/api/curator/probes/run", json={"limit": 5})
    assert res.status_code == 200
    assert res.get_json() == {"probed": 2}
    assert post.call_args.args[0] == "http://curator.test:11436/api/probes/run"
    assert post.call_args.kwargs["json"] == {"limit": 5}


def test_route_probe_is_relayed_with_a_safe_id(client, monkeypatch):
    monkeypatch.setattr(web_app, "CURATOR_URL", "http://curator.test:11436")
    monkeypatch.setattr(web_app, "CURATOR_TOKEN", "")
    with patch("web.app.httpx.post", return_value=_Resp(body={"route_id": "route_abc"})) as post:
        res = client.post("/api/curator/routes/route_abc/probe", json={"tier": "text"})
    assert res.status_code == 200
    assert post.call_args.args[0] == "http://curator.test:11436/api/routes/route_abc/probe"
    assert post.call_args.kwargs["json"] == {"tier": "text"}


def test_route_probe_refuses_unsafe_ids_and_wrong_methods(client):
    with patch("web.app.httpx.post") as post, patch("web.app.httpx.get") as get:
        for path in (
            "/api/curator/routes/a.b/probe",
            "/api/curator/routes/route_abc/extra/probe",
            "/api/curator/routes/route_abc%2fdelete/probe",
        ):
            assert client.post(path).status_code == 404, path
        # A route probe is a POST only; a GET is not an allowlisted path.
        assert client.get("/api/curator/routes/route_abc/probe").status_code == 404
    post.assert_not_called()
    get.assert_not_called()


def test_events_forward_hide_heartbeats_and_drop_garbage(client, monkeypatch):
    monkeypatch.setattr(web_app, "CURATOR_URL", "http://curator.test:11436")
    with patch("web.app.httpx.get", return_value=_Resp()) as get:
        client.get("/api/curator/jobs/job_1/events?after=5&hide_heartbeats=true")
        assert get.call_args.kwargs["params"] == {"after": "5", "hide_heartbeats": "true"}
        client.get("/api/curator/jobs/job_1/events?hide_heartbeats=maybe")
        assert get.call_args.kwargs["params"] is None


def test_probe_and_refresh_endpoints_get_their_longer_timeout(client, monkeypatch):
    monkeypatch.setattr(web_app, "CURATOR_URL", "http://curator.test:11436")
    with patch("web.app.httpx.post", return_value=_Resp()) as post:
        client.post("/api/curator/probes/run", json={})
        assert post.call_args.kwargs["timeout"] == 60.0
        client.post("/api/curator/routes/route_abc/probe", json={})
        assert post.call_args.kwargs["timeout"] == 60.0
        client.post("/api/curator/catalog/refresh", json={})
        assert post.call_args.kwargs["timeout"] == 120.0
    with patch("web.app.httpx.get", return_value=_Resp()) as get:
        client.get("/api/curator/provider-status")
        assert get.call_args.kwargs["timeout"] == 15.0


def test_a_curator_timeout_is_a_clean_504(client):
    with patch("web.app.httpx.get", side_effect=httpx.ReadTimeout("slow")):
        res = client.get("/api/curator/jobs")
    assert res.status_code == 504
    assert res.get_json()["error"] == "curator service timed out"


def test_costs_endpoint_is_relayed(client, monkeypatch):
    monkeypatch.setattr(web_app, "CURATOR_URL", "http://curator.test:11436")
    monkeypatch.setattr(web_app, "CURATOR_TOKEN", "")
    with patch("web.app.httpx.get", return_value=_Resp(body={"overall": {}, "rows": [], "series": [], "coverage": {}})) as get:
        res = client.get("/api/curator/costs")
    assert res.status_code == 200
    assert get.call_args.args[0] == "http://curator.test:11436/api/costs"
    assert get.call_args.kwargs["headers"] == {}


def test_costs_endpoint_forwards_query_params(client, monkeypatch):
    monkeypatch.setattr(web_app, "CURATOR_URL", "http://curator.test:11436")
    with patch("web.app.httpx.get", return_value=_Resp()) as get:
        client.get("/api/curator/costs?group=model&from=2025-01-01&to=2025-01-31&model=test-model")
        assert get.call_args.args[0] == "http://curator.test:11436/api/costs"
        assert get.call_args.kwargs["params"] == {"group": "model", "from": "2025-01-01", "to": "2025-01-31", "model": "test-model"}


def test_costs_csv_endpoint_is_relayed(client, monkeypatch):
    monkeypatch.setattr(web_app, "CURATOR_URL", "http://curator.test:11436")
    monkeypatch.setattr(web_app, "CURATOR_TOKEN", "")
    with patch("web.app.httpx.get", return_value=_Resp(body="group,paid_usd\noverall,0.0")) as get:
        res = client.get("/api/curator/costs.csv")
    assert res.status_code == 200
    assert get.call_args.args[0] == "http://curator.test:11436/api/costs.csv"
    assert get.call_args.kwargs["headers"] == {}


def test_costs_csv_endpoint_forwards_query_params(client, monkeypatch):
    monkeypatch.setattr(web_app, "CURATOR_URL", "http://curator.test:11436")
    with patch("web.app.httpx.get", return_value=_Resp()) as get:
        client.get("/api/curator/costs.csv?group=day&from=2025-01-01")
        assert get.call_args.args[0] == "http://curator.test:11436/api/costs.csv"
        assert get.call_args.kwargs["params"] == {"group": "day", "from": "2025-01-01"}


def test_costs_endpoints_require_get_method(client):
    with patch("web.app.httpx.get") as get, patch("web.app.httpx.post") as post:
        assert client.post("/api/curator/costs").status_code == 404
        assert client.post("/api/curator/costs.csv").status_code == 404
    get.assert_not_called()
    post.assert_not_called()
