"""Every rejected job shows why, and its work and session are used again.

Covers brief items 1-3: a rejection always carries a plain-word reason (422 on
an empty one), job rows expose a ``rejection`` block with the work kept, old
rejections say "No reason was recorded" instead of an invented reason, and a
new job in a rejected job's worktree goes on in the same session.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from curator.api import NO_RECORDED_REASON, CuratorAPI, RejectionReasonRequired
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


def make_job(api: CuratorAPI, worktree: str, *, state: str = "awaiting_review", **kwargs) -> str:
    """A job row ready for review, with its brief written next to the worktree."""
    brief = Path(worktree) / "brief.md"
    brief.write_text("# Fix the widget\n\nMake the spinner stop.\n", encoding="utf-8")
    job_id = api.supervisor.create_job(
        worktree=worktree, brief_path=str(brief), kind="backend_agentic", **kwargs
    )
    if state != "requested":
        api.store.execute("UPDATE jobs SET state=? WHERE id=?", (state, job_id))
    return job_id


# ------------------------------------------------------------- empty reason
def test_a_rejection_without_a_reason_is_refused(store, api, worktree):
    job_id = make_job(api, worktree)
    with pytest.raises(RejectionReasonRequired):
        api.record_review(job_id, "rejected", "   ")
    row = api.job(job_id)
    assert row["state"] == "awaiting_review", "an empty rejection settles nothing"
    assert not row["rejection_reason"]


def test_a_whitespace_review_note_is_still_a_reason(store, api, worktree):
    job_id = make_job(api, worktree)
    api.record_review(job_id, "rejected", "  the loop never exits  ")
    assert api.job(job_id)["rejection_reason"] == "the loop never exits"


# ------------------------------------------------- rejection facts on the job
def test_a_rejection_records_who_when_and_the_work_kept(store, api, worktree):
    base_sha = git_head(worktree)
    job_id = make_job(api, worktree, base_sha=base_sha)
    commit_file(worktree, "fix.py", "x = 1\n", "Fix the spinner")
    Path(worktree, "scratch.txt").write_text("tinker\n", encoding="utf-8")

    api.record_review(job_id, "rejected", "the spinner never stops")

    row = api.job(job_id)
    assert row["state"] == "rejected"
    assert row["rejection_reason"] == "the spinner never stops"
    assert row["rejection_by"] == "person"
    assert row["rejection_at"], "the rejection is stamped"
    kept = json.loads(row["work_kept_json"])
    assert Path(kept["worktree"]).name == "wt"
    assert kept["branch"] == row["branch"]
    assert kept["head_sha"] == git_head(worktree)
    assert [c["subject"] for c in kept["commits"]] == ["Fix the spinner"]
    assert any("scratch.txt" in line for line in kept["uncommitted"])


def test_job_rows_carry_the_rejection_block(store, api, worktree):
    job_id = make_job(api, worktree)
    api.record_review(job_id, "rejected", "the loop never exits")

    detail = api.job(job_id)
    rejection = detail["rejection"]
    assert rejection["reason"] == "the loop never exits"
    assert rejection["by"] == "person"
    assert rejection["at"]
    assert rejection["follow_up_job_id"] is None
    assert rejection["work_kept"]["worktree"]

    listed = api.jobs(limit=10)
    match = [job for job in listed if job["id"] == job_id]
    assert match and match[0]["rejection"]["reason"] == "the loop never exits"


def test_a_non_rejected_job_has_no_rejection_block(store, api, worktree):
    job_id = make_job(api, worktree, state="running")
    assert api.job(job_id)["rejection"] is None


def test_an_old_rejection_shows_no_reason_was_recorded(store, api, worktree):
    job_id = make_job(api, worktree, state="rejected")
    rejection = api.job(job_id)["rejection"]
    assert rejection["reason"] == NO_RECORDED_REASON == "No reason was recorded"
    assert rejection["by"] is None and rejection["at"] is None
    assert rejection["work_kept"] is None


def test_a_rejected_accepted_job_is_not_read_as_rejected(store, api, worktree):
    """A review row says nothing once the job was later accepted."""
    job_id = make_job(api, worktree)
    api.record_review(job_id, "rejected", "wrong fix")
    # Accept it - the rejection data should be cleared automatically
    api.store.execute("UPDATE jobs SET state='awaiting_review' WHERE id=?", (job_id,))
    api.record_review(job_id, "accepted", "fixed in a later round")
    assert api.job(job_id)["rejection"] is None


# -------------------------------------------------------------- reconcile
def test_reconcile_keeps_the_rejection_reason_from_the_review(store, api, worktree):
    job_id = make_job(api, worktree)
    api.store.execute(
        "INSERT INTO reviews (job_id, round, decision, ci_evidence_json, created_at)"
        " VALUES (?,?,?,?,?)",
        (job_id, 1, "rejected", json.dumps({"note": "login never checks the password"}), "t"),
    )
    result = api.reconcile_pushed_jobs(fetch=False, search_roots=[])
    assert result["jobs"] == [{"job_id": job_id, "decision": "rejected"}]
    row = api.job(job_id)
    assert row["state"] == "rejected"
    assert row["rejection_reason"] == "login never checks the password"
    assert row["rejection_by"] == "person"


def test_reconcile_of_an_old_wordless_rejection_records_no_invented_reason(store, api, worktree):
    job_id = make_job(api, worktree)
    api.store.execute(
        "INSERT INTO reviews (job_id, round, decision, ci_evidence_json, created_at)"
        " VALUES (?,?,?,?,?)",
        (job_id, 1, "rejected", json.dumps({"note": ""}), "t"),
    )
    api.reconcile_pushed_jobs(fetch=False, search_roots=[])
    row = api.job(job_id)
    assert row["state"] == "rejected"
    assert not row["rejection_reason"]
    assert api.job(job_id)["rejection"]["reason"] == NO_RECORDED_REASON


# -------------------------------------------------- session of rejected work
def test_the_newest_session_of_a_rejected_job_stays_in_use(store, api, worktree):
    """A rejected worktree keeps its newest session: the next job continues it."""
    job_id = make_job(api, worktree)
    api.store.execute(
        "INSERT INTO attempts (id, job_id, attempt_number, session_id, started_at)"
        " VALUES (?,?,?,?,?)",
        ("att_rej", job_id, 1, "sess_rejected_1", "t"),
    )
    api.record_review(job_id, "rejected", "the import is missing")

    assert "sess_rejected_1" in store.sessions_in_use()


def test_an_older_session_of_a_rejected_job_is_not_kept(store, api, worktree):
    """Only the newest session per worktree survives; older ones may be swept."""
    job_id = make_job(api, worktree)
    api.store.execute(
        "INSERT INTO attempts (id, job_id, attempt_number, session_id, started_at)"
        " VALUES (?,?,?,?,?)",
        ("att_old", job_id, 1, "sess_old", "t0"),
    )
    api.store.execute(
        "INSERT INTO attempts (id, job_id, attempt_number, session_id, started_at)"
        " VALUES (?,?,?,?,?)",
        ("att_new", job_id, 2, "sess_new", "t9"),
    )
    api.record_review(job_id, "rejected", "stale branch of the loop")
    in_use = store.sessions_in_use()
    assert "sess_new" in in_use
    assert "sess_old" not in in_use


def test_a_new_job_in_a_rejected_worktree_resumes_its_session(store, api, worktree):
    """The continue path's new job goes on in the rejected job's session."""
    rejected = make_job(api, worktree)
    api.store.execute(
        "INSERT INTO attempts (id, job_id, attempt_number, session_id, started_at)"
        " VALUES (?,?,?,?,?)",
        ("att_rej", rejected, 1, "sess_rejected_1", "t"),
    )
    api.record_review(rejected, "rejected", "the import is missing")
    api.harness.add_session("sess_rejected_1", directory=worktree)

    follow_brief = Path(worktree) / "brief-continue.md"
    follow_brief.write_text("fix the import\n", encoding="utf-8")
    follow_id = api.supervisor.create_job(worktree=worktree, brief_path=str(follow_brief))
    follow = api.supervisor.job(follow_id)

    assert api.supervisor._resumable_session(follow) == "sess_rejected_1"
