"""Enriched job summaries and human review records: API and HTTP surface."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from curator.api import CuratorAPI
from curator.server import create_app
from curator.store import Store, new_id
from tests.curator_fakes import FakeHarness, seed_route
from tests.test_curator_server import LOCAL

ROUTE_ID = "r1"


@pytest.fixture
def store(tmp_path):
    store = Store(tmp_path / "curator.db")
    yield store
    store.close()


@pytest.fixture
def api(store, tmp_path):
    return CuratorAPI(store, harness=FakeHarness(worktree=str(tmp_path)))


@pytest.fixture
def client(api, monkeypatch):
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    return TestClient(create_app(api))


def _write_brief(tmp_path, heading: str = "# Places chunk 3") -> str:
    brief = tmp_path / "brief.md"
    brief.write_text(f"{heading}\n\nDo the thing.\n", encoding="utf-8")
    return str(brief)


def _insert_attempt(store: Store, job_id: str, attempt_number: int, started_at: str, ended_at: str | None) -> None:
    store.execute(
        "INSERT INTO attempts (id, job_id, route_id, attempt_number, started_at, ended_at)"
        " VALUES (?, ?, ?, ?, ?, ?)",
        (new_id("attempt"), job_id, ROUTE_ID, attempt_number, started_at, ended_at),
    )


def _seed_finished_job(api, store: Store, tmp_path) -> tuple[str, str]:
    """A two-attempt job with commit, fixup and DONE history, awaiting review."""
    seed_route(store, ROUTE_ID, native_id=LOCAL)
    brief_path = _write_brief(tmp_path)
    job_id = api.supervisor.create_job(worktree=str(tmp_path), brief_path=brief_path)

    now = datetime.now(UTC)
    _insert_attempt(store, job_id, 1, (now - timedelta(minutes=10)).isoformat(), (now - timedelta(minutes=5)).isoformat())
    _insert_attempt(store, job_id, 2, (now - timedelta(minutes=5)).isoformat(), (now - timedelta(minutes=4)).isoformat())
    store.append_event(job_id, "COMMIT", {"subject": "Add places chunk 3"})
    store.append_event(job_id, "VERIFY_FIXUP", {"reasons": ["weak-model diff artifacts: x"]})
    done = store.append_event(job_id, "DONE", {"job_id": job_id})
    store.execute("UPDATE jobs SET state='awaiting_review' WHERE id=?", (job_id,))
    return job_id, done["created_at"]


def test_job_summary_reports_model_attempts_timing_and_work(api, store, tmp_path):
    job_id, done_at = _seed_finished_job(api, store, tmp_path)

    rows = api.jobs()
    row = next(r for r in rows if r["id"] == job_id)
    assert row["model"] == LOCAL
    assert row["attempts"] == 2
    assert row["started_at"] == min(a["started_at"] for a in store.fetchall(
        "SELECT started_at FROM attempts WHERE job_id=?", (job_id,)))
    assert row["ended_at"] == done_at
    run_seconds = int((datetime.fromisoformat(done_at) - datetime.fromisoformat(row["started_at"])).total_seconds())
    assert row["run_seconds"] == run_seconds
    assert row["fixups"] == ["weak-model diff artifacts: x"]
    assert row["commits"] == 1
    assert row["last_commit"] == "Add places chunk 3"
    assert row["title"] == "Places chunk 3"
    assert row["review"] is None


def test_job_endpoint_matches_the_list_row(api, store, tmp_path):
    job_id, _ = _seed_finished_job(api, store, tmp_path)
    listed = next(r for r in api.jobs() if r["id"] == job_id)
    assert api.job(job_id) == listed


def test_job_without_attempts_has_an_empty_summary(api, store, tmp_path):
    seed_route(store, ROUTE_ID, native_id=LOCAL)
    job_id = api.supervisor.create_job(worktree=str(tmp_path), brief_path=_write_brief(tmp_path))

    row = api.job(job_id)
    assert row["model"] is None
    assert row["attempts"] == 0
    assert row["started_at"] is None
    assert row["ended_at"] is None
    assert row["run_seconds"] is None
    assert row["fixups"] == []
    assert row["commits"] == 0
    assert row["last_commit"] is None
    assert row["title"] == "Places chunk 3"
    assert row["review"] is None


def test_title_is_none_for_unreadable_brief_and_cut_to_120_chars(api, store, tmp_path):
    missing = api.supervisor.create_job(worktree=str(tmp_path), brief_path=str(tmp_path / "gone.md"))
    long_heading = "# " + ("x" * 200)
    long_job = api.supervisor.create_job(worktree=str(tmp_path), brief_path=_write_brief(tmp_path, long_heading))

    assert api.job(missing)["title"] is None
    cut = api.job(long_job)["title"]
    assert len(cut) == 120
    assert cut == "x" * 120


def test_jobs_limit_returns_the_newest_rows(api, store, tmp_path):
    seed_route(store, ROUTE_ID, native_id=LOCAL)
    created = [
        api.supervisor.create_job(worktree=str(tmp_path), brief_path=_write_brief(tmp_path))
        for _ in range(3)
    ]

    rows = api.jobs(limit=2)
    assert [r["id"] for r in rows] == created[-1:-3:-1]


def test_jobs_endpoint_clamps_limit(client: TestClient, api, store, tmp_path):
    seed_route(store, ROUTE_ID, native_id=LOCAL)
    for _ in range(3):
        api.supervisor.create_job(worktree=str(tmp_path), brief_path=_write_brief(tmp_path))

    assert client.get("/api/jobs", params={"limit": 2}).json()["count"] == 2
    assert client.get("/api/jobs", params={"limit": 0}).json()["count"] == 1
    assert client.get("/api/jobs", params={"limit": 9999}).json()["count"] == 3


def test_review_records_rounds_latest_and_reviewed_event(client: TestClient, api, store, tmp_path):
    job_id, _ = _seed_finished_job(api, store, tmp_path)

    first = client.post(f"/api/jobs/{job_id}/review", json={"decision": "accepted_with_fixes", "note": "ship it"})
    assert first.status_code == 200
    assert first.json() == {"job_id": job_id, "round": 1, "decision": "accepted_with_fixes"}

    second = client.post(f"/api/jobs/{job_id}/review", json={"decision": "accepted", "note": "looks good now"})
    assert second.status_code == 200
    assert second.json() == {"job_id": job_id, "round": 2, "decision": "accepted"}

    review = api.job(job_id)["review"]
    assert review["decision"] == "accepted"
    assert review["note"] == "looks good now"
    assert review["round"] == 2
    assert review["created_at"]

    rounds = store.fetchall("SELECT round, decision, ci_evidence_json FROM reviews WHERE job_id=? ORDER BY round", (job_id,))
    assert [(r["round"], r["decision"]) for r in rounds] == [(1, "accepted_with_fixes"), (2, "accepted")]
    assert [json.loads(r["ci_evidence_json"]) for r in rounds] == [
        {"note": "ship it"},
        {"note": "looks good now"},
    ]

    reviewed = [e for e in store.events(job_id) if e["type"] == "REVIEWED"]
    assert [e["payload"]["round"] for e in reviewed] == [1, 2]
    assert reviewed[0]["payload"] == {"decision": "accepted_with_fixes", "note": "ship it", "round": 1}
    assert reviewed[1]["payload"] == {"decision": "accepted", "note": "looks good now", "round": 2}


def test_review_refuses_unknown_decisions_and_unknown_jobs(client: TestClient, api, store, tmp_path):
    seed_route(store, ROUTE_ID, native_id=LOCAL)
    job_id = api.supervisor.create_job(worktree=str(tmp_path), brief_path=_write_brief(tmp_path))

    bad = client.post(f"/api/jobs/{job_id}/review", json={"decision": "shipit"})
    assert bad.status_code == 422

    missing = client.post("/api/jobs/job_nope/review", json={"decision": "accepted"})
    assert missing.status_code == 404


def test_job_summary_exposes_provider_wait_reason_session_and_brief_summary(api, store, tmp_path):
    job_id, _ = _seed_finished_job(api, store, tmp_path)
    # Simulate a latest attempt session id.
    store.execute(
        "UPDATE attempts SET session_id=? WHERE job_id=? AND attempt_number=2",
        ("sess-123", job_id),
    )

    row = api.job(job_id)
    assert row["model_provider_id"] == "opencode"
    assert row["provider"] == "opencode"
    assert row["wait_reason"] is None
    assert row["session_id"] == "sess-123"
    assert row["brief_summary"] is not None
    assert "Places chunk 3" in row["brief_summary"]


def test_job_without_attempt_gets_provider_from_model_prefix_and_wait_reason(api, store, tmp_path):
    # A queued job with no attempts but a model-like id in the route is unusual;
    # provider falls back to model prefix parsing when no attempt route exists.
    job_id = api.supervisor.create_job(worktree=str(tmp_path), brief_path=_write_brief(tmp_path))
    row = api.job(job_id)
    assert row["model"] is None
    assert row["model_provider_id"] is None
    assert row["session_id"] is None
    # No other active job holds this worktree; requested/queued means waiting.
    assert row["state"] in ("requested", "queued")
    assert row["wait_reason"] == "waiting for capacity"


def test_provider_from_model_parses_prefix_without_known_list():
    from curator.api import provider_from_model

    assert provider_from_model("vendor/model-name") == "vendor"
    assert provider_from_model("a/b/c") == "a"
    assert provider_from_model("local-model.gguf") is None
    assert provider_from_model("") is None
    assert provider_from_model(None) is None


def test_jobs_endpoint_includes_provider_counts_summary(client: TestClient, api, store, tmp_path):
    job_id, _ = _seed_finished_job(api, store, tmp_path)
    # Make it look running so it appears in running_by_provider.
    store.execute("UPDATE jobs SET state='running' WHERE id=?", (job_id,))

    res = client.get("/api/jobs", params={"limit": 10})
    assert res.status_code == 200
    body = res.json()
    assert "summary" in body
    summary = body["summary"]
    assert summary["provider_counts"] == {"opencode": 1}
    assert summary["running_by_provider"] == {"opencode": 1}
    assert summary["running_total"] == 1
    assert summary["queued"] == 0

    # The per-job row still exposes provider.
    row = next(r for r in body["jobs"] if r["id"] == job_id)
    assert row["provider"] == "opencode"
    assert row["model_provider_id"] == "opencode"


def test_brief_title_falls_back_to_first_nonempty_line_for_historical_briefs(tmp_path):
    from curator.api import _brief_title

    brief = tmp_path / "old.md"
    brief.write_text("\n\n- Fix the legacy widget\n\nMore details\n", encoding="utf-8")
    assert _brief_title(str(brief)) == "Fix the legacy widget"


def test_job_summary_uses_fallback_title_for_historical_brief_without_heading(api, store, tmp_path):
    seed_route(store, ROUTE_ID, native_id=LOCAL)
    brief = tmp_path / "legacy.md"
    brief.write_text("\nDo the migration safely\n\nDetails...\n", encoding="utf-8")
    job_id = api.supervisor.create_job(worktree=str(tmp_path), brief_path=str(brief))

    row = api.job(job_id)
    assert row["title"] == "Do the migration safely"
