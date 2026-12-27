"""One review is one session: what a reviewer has read is not read again (Dec 2026: 62 of 114 reviews in a day)."""

from __future__ import annotations

import subprocess
import time
from types import SimpleNamespace

import pytest

from curator.api import CuratorAPI
from tests.curator_fakes import FakeHarness
from tests.test_curator_checks import _ai_review_setup

VERDICT = '{"verdict": "approved", "summary": "ok", "issues": []}'
READ = {"type": "assistant", "content": [{"type": "tool"}]}


class ReviewHarness(FakeHarness):
    """Keeps one session per fresh review, as OpenCode does, and records who continues it."""

    def __init__(self, worktree, answers):
        super().__init__(worktree=worktree)
        self.answers, self.fresh, self.continued, self.stopped = list(answers), [], [], []
        self.sessions: dict[str, dict] = {}
        self.messages: list[dict] = [READ, {"type": "idle", "outcome": "succeeded"}]

    def _answer(self):
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer if isinstance(answer, SimpleNamespace) else SimpleNamespace(stdout=answer)

    def probe(self, model, prompt, *, cwd, timeout, session_id=None):
        if session_id:
            self.continued.append((model, session_id, prompt.split(".")[0]))
        else:
            self.fresh.append(model)
            name = f"ses_{len(self.fresh)}"
            self.sessions[name] = {"id": name, "time": {"created": time.time() * 1000}}
        return self._answer()

    def sessions_in_worktree(self, worktree, *, cwd=None):
        return list(self.sessions.values())

    def all_messages(self, session_id, *, cwd):
        return self.messages

    def session_tokens(self, session_id, *, cwd):
        return 30_000

    def interrupt_session(self, session_id, *, cwd):
        self.stopped.append(session_id)
        return True


@pytest.fixture
def review(tmp_path, monkeypatch):
    store, worktree, job_id = _ai_review_setup(tmp_path)

    def run(answers, *, messages=None, contexts=(200_000, 200_000), old_session=False):
        ranked = [{"id": f"r{i}", "native_id": f"p/model-{i}", "context_tokens": c} for i, c in enumerate(contexts)]
        monkeypatch.setattr("curator.api.rank_reviewer_routes", lambda *_a, **_k: ranked)
        harness = ReviewHarness(worktree, answers)
        if messages is not None:
            harness.messages = messages
        if old_session:
            harness.sessions["ses_old"] = {"id": "ses_old", "time": {"created": (time.time() - 3600) * 1000}}
        api = CuratorAPI(store, harness=harness)
        return api.ai_review_job(job_id), harness, [e["type"] for e in store.events(job_id)]

    return run


def test_a_reviewer_that_stopped_is_asked_for_its_verdict(review):
    result, harness, events = review(["I looked at the first file and", VERDICT])
    assert result["status"] == "approved"
    assert harness.continued == [("p/model-0", "ses_1", "You stopped before giving the verdict of this review")]
    assert len(harness.fresh) == 1 and "AI_REVIEW_FALLBACK" not in events


def test_the_next_reviewer_goes_on_in_the_same_session(review):
    result, harness, events = review([subprocess.TimeoutExpired("opencode", 300), VERDICT])
    assert result["status"] == "approved"
    assert harness.fresh == ["p/model-0"]
    assert harness.continued[0][:2] == ("p/model-1", "ses_1")
    assert harness.stopped == ["ses_1"]  # the one that was cut off no longer works in there
    assert "AI_REVIEW_CONTINUED" in events


def test_a_model_its_provider_stopped_is_not_asked_again(review):
    ended = [READ, {"type": "idle", "outcome": "failed", "error": {"type": "provider.rate-limit"}}]
    result, harness, _events = review(["", VERDICT], messages=ended)
    assert result["status"] == "approved"
    assert [model for model, *_ in harness.continued] == ["p/model-1"]


def test_a_session_without_work_is_not_continued(review):
    result, harness, _events = review(["", VERDICT], messages=[{"type": "user"}])
    assert result["status"] == "approved" and harness.fresh == ["p/model-0", "p/model-1"]


def test_a_session_too_large_for_the_next_model_is_not_continued(review):
    result, harness, _events = review([subprocess.TimeoutExpired("opencode", 300), VERDICT], contexts=(200_000, 32_000))
    assert result["status"] == "approved" and harness.fresh == ["p/model-0", "p/model-1"]


def test_an_earlier_round_is_never_continued(review):
    result, harness, _events = review([subprocess.TimeoutExpired("opencode", 300), VERDICT], old_session=True)
    assert result["status"] == "approved"
    assert all(session != "ses_old" for _model, session, _ in harness.continued)


@pytest.mark.parametrize(("told", "state"), [
    ("! retrying (attempt 3): Rate limit exceeded for model x (limit: 16000 input tokens per minute). Please retry in 39s", "rate_limited"),
    ("Error: `reasoning_format` is not supported with this model", "refused"),
])
def test_what_the_provider_said_is_kept_and_not_called_an_empty_answer(review, monkeypatch, told, state):
    rested = []
    monkeypatch.setattr(CuratorAPI, "_rest_the_route", lambda _s, route, why, _d: rested.append((route["id"], why)))
    seen = []
    keep = CuratorAPI._emit_ai_review_fallback
    monkeypatch.setattr(CuratorAPI, "_emit_ai_review_fallback",
                        lambda s, *a: (seen.append(a[1:]), keep(s, *a))[1])
    refused = SimpleNamespace(stdout="\x1b[0m\n", stderr=f"\x1b[91m{told}\x1b[0m", returncode=1)
    result, _harness, _events = review([refused, VERDICT], messages=[{"type": "user"}])
    assert result["status"] == "approved"
    assert rested == [("r0", state)]
    assert seen[0][:2] == ("p/model-0", state) and seen[0][2] in told + " "


def test_only_a_note_about_the_model_is_not_a_refusal():
    worked = SimpleNamespace(stdout="", stderr="> build · some-model", returncode=0)
    assert CuratorAPI._reviewer_said(worked) == ""


def test_when_every_provider_is_full_the_job_only_waits(review, monkeypatch):
    monkeypatch.setattr(CuratorAPI, "_rest_the_route", lambda *_a: None)
    full = SimpleNamespace(stdout="", stderr="Rate limit exceeded. Please retry in 39s", returncode=1)
    emitted = []
    keep = CuratorAPI.ai_review_job

    def watched(self, job_id):
        emit = self.supervisor.emit
        self.supervisor.emit = lambda job, kind, payload: (emitted.append((kind, payload)), emit(job, kind, payload))[1]
        return keep(self, job_id)

    monkeypatch.setattr(CuratorAPI, "ai_review_job", watched)
    result, *_ = review([full, full], messages=[{"type": "user"}])
    assert result["status"] == "reviewer_failed"
    assert [p["reason"] for kind, p in emitted if kind == "AI_REVIEW_EXHAUSTED"] == ["reviewers full"]
