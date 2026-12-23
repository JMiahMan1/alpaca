"""The "Fix it, keep the work" endpoint: POST /api/jobs/{id}/continue.

Brief items 2-4 and 6 at the HTTP surface: a rejected job can be continued,
which makes a follow-up job that keeps the worktree's code and session and
carries the rejection reason and the open review comments at its top, once,
marked as what to correct. The endpoint is idempotent (a second press returns
the follow-up that exists) and refuses, in plain words, while a job is still
open in that worktree.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from curator.api import CuratorAPI
from curator.server import create_app
from curator.store import Store
from tests.curator_fakes import FakeHarness, commit_file, git_head, init_worktree


@pytest.fixture
def store(tmp_path):
    store = Store(tmp_path / "curator.db")
    yield store
    store.close()


@pytest.fixture
def worktree(tmp_path) -> str:
    return init_worktree(tmp_path / "wt")


@pytest.fixture
def api(store, worktree):
    return CuratorAPI(store, harness=FakeHarness(worktree=worktree))


@pytest.fixture
def client(api, tmp_path, monkeypatch):
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    brief_dir = tmp_path / "briefs"
    brief_dir.mkdir()
    os.environ["CURATOR_WORKTREE_ROOTS"] = str(tmp_path)
    monkeypatch.setenv("CURATOR_WORKTREE_ROOTS", str(tmp_path))
    app = create_app(api=api, store=api.store, job_runner=lambda *_args: None, brief_dir=brief_dir)
    return TestClient(app)


def make_rejected_job(api: CuratorAPI, worktree: str, brief_text: str = "# Fix the widget\n\nMake the spinner stop.", **kwargs) -> str:
    """A rejected job with its reason recorded, ready for continuation."""
    reason = str(kwargs.pop("reason", "the spinner never stops") or "").strip()
    brief = Path(worktree) / "brief.md"
    brief.write_text(brief_text, encoding="utf-8")
    job_id = api.supervisor.create_job(worktree=worktree, brief_path=str(brief), kind="backend_agentic", **kwargs)
    api.store.execute("UPDATE jobs SET state='awaiting_review' WHERE id=?", (job_id,))
    api.record_review(job_id, "rejected", reason)
    assert api.job(job_id)["state"] == "rejected"
    return job_id


def test_continue_requires_a_rejected_job(client, api, worktree):
    job_id = api.supervisor.create_job(
        worktree=worktree, brief_path=str(Path(worktree) / "b.md"), kind="backend_agentic"
    )
    api.store.execute("UPDATE jobs SET state='awaiting_review' WHERE id=?", (job_id,))
    resp = client.post(f"/api/jobs/{job_id}/continue")
    assert resp.status_code == 409
    assert "only a rejected job" in resp.json()["detail"]


def test_continue_unknown_job_is_404(client):
    resp = client.post("/api/jobs/job_nope/continue")
    assert resp.status_code == 404
    assert resp.json()["detail"] == "no such job"


def test_continue_happy_path_creates_a_linked_follow_up_job(client, api, worktree):
    job_id = make_rejected_job(api, worktree)
    original_brief = Path(worktree, "brief.md").read_text(encoding="utf-8")

    resp = client.post(f"/api/jobs/{job_id}/continue", json={"instructions": "Add a regression test."})
    assert resp.status_code == 202
    body = resp.json()
    assert body["continued_from"] == job_id
    assert body["existing"] is False
    follow_id = body["job_id"]
    assert follow_id != job_id

    # Linked both ways.
    old = api.job(job_id)
    assert old["follow_up_job_id"] == follow_id
    follow = api.job(follow_id)
    assert follow["continues_job_id"] == job_id
    assert follow["state"] == "queued"
    assert follow["worktree"] == worktree
    assert follow["requested_by"] == "fix-it-keep-the-work"
    assert follow["title"].startswith("Fix it, keep the work")

    # The follow-up brief opens with what to correct and keeps the original.
    brief_text = Path(follow["brief_path"]).read_text(encoding="utf-8")
    assert "## Fix it, keep the work: what to correct" in brief_text
    assert "the spinner never stops" in brief_text
    assert "Add a regression test." in brief_text
    assert "Make the spinner stop." in brief_text  # the original brief survives
    assert original_brief.split("Make the spinner stop.")[0] in brief_text
    assert brief_text.count("the spinner never stops") == 1  # not repeated

    # CONTINUED events on both ends.
    old_events = [e["type"] for e in api.store.events(job_id)]
    follow_events = [e["type"] for e in api.store.events(follow_id)]
    assert "CONTINUED" in old_events and "CONTINUED" in follow_events


def test_continue_is_idempotent(client, api, worktree):
    job_id = make_rejected_job(api, worktree)
    first = client.post(f"/api/jobs/{job_id}/continue").json()
    second = client.post(f"/api/jobs/{job_id}/continue").json()
    assert first["job_id"] == second["job_id"]
    assert second["existing"] is True
    assert second["job_id"] != job_id
    # Exactly one follow-up job exists for this rejection.
    rows = api.store.fetchall("SELECT id FROM jobs WHERE continues_job_id=?", (job_id,))
    assert len(rows) == 1


def test_continue_refuses_while_a_job_is_open_in_the_worktree(client, api, worktree):
    job_id = make_rejected_job(api, worktree)
    other = api.supervisor.create_job(
        worktree=worktree, brief_path=str(Path(worktree) / "b.md"), kind="backend_agentic"
    )
    api.store.execute("UPDATE jobs SET state='queued' WHERE id=?", (other,))

    resp = client.post(f"/api/jobs/{job_id}/continue")
    assert resp.status_code == 409
    detail = resp.json()["detail"]
    assert "still has an open job" in detail and other in detail


def test_continue_without_a_body_works(client, api, worktree):
    job_id = make_rejected_job(api, worktree)
    resp = client.post(f"/api/jobs/{job_id}/continue")
    assert resp.status_code == 202
    assert resp.json()["continued_from"] == job_id


def test_review_rejection_with_a_blank_note_is_422(client, api, worktree):
    job_id = make_rejected_job(api, worktree)
    # Reset to a reviewable state so the endpoint is reachable.
    api.store.execute("UPDATE jobs SET state='awaiting_review' WHERE id=?", (job_id,))
    resp = client.post(f"/api/jobs/{job_id}/review", json={"decision": "rejected", "note": ""})
    assert resp.status_code == 422
    assert "reason" in resp.json()["detail"].lower()


def test_review_accept_without_reason_is_allowed(client, api, worktree):
    job_id = make_rejected_job(api, worktree)
    api.store.execute("UPDATE jobs SET state='awaiting_review' WHERE id=?", (job_id,))
    resp = client.post(f"/api/jobs/{job_id}/review", json={"decision": "accepted", "note": ""})
    assert resp.status_code == 200


def test_continue_carries_the_work_kept_snapshot(client, api, worktree):
    base_sha = git_head(worktree)
    job_id = make_rejected_job(api, worktree, base_sha=base_sha)
    commit_file(worktree, "fix.py", "x = 1\n", "Fix the spinner")
    api.record_review(job_id, "rejected", "the spinner never stops")

    resp = client.post(f"/api/jobs/{job_id}/continue")
    assert resp.status_code == 202
    kept = resp.json()["work_kept"]
    assert kept["worktree"] == worktree
    assert kept["head_sha"] == git_head(worktree)
    assert any(c["subject"] == "Fix the spinner" for c in kept["commits"])
