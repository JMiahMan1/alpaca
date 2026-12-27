"""One session per job: it goes on whatever model works in it, and whatever ended the last one."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from curator.session_notes import message_text, write_session_notes
from curator.sessions import cleanup_sweep
from curator.supervisor import StallWatchdog
from tests.curator_fakes import FakeHandle, FakeHarness, route_row
from tests.test_curator_supervisor import (  # noqa: F401 - fixtures
    Clock,
    create_job,
    finishing_worker,
    harness,
    job_dir,
    make_supervisor,
    scripted_launcher,
    store,
    worktree,
    write_brief,
)

BIG = "bigco/large"
BIG2 = "otherco/large"
SMALL = "smallco/tiny"


def plan(*routes: dict[str, Any]) -> Any:
    return SimpleNamespace(ranked=[SimpleNamespace(route=route) for route in routes])


def failing(client: FakeHarness, tree: str, session: str, message: str) -> Any:
    """An attempt that works in its session, then ends with ``message``."""

    def behavior(entry: Any, prompt: str, resume: bool, state: Any) -> FakeHandle:
        current = state.continue_session_id or session
        if current not in {row["id"] for row in client.sessions}:
            client.add_session(current, tree)
        client.set_message(current, [FakeHarness.text_part(f"worked on {entry.native_id}")])
        state.session_id = current
        state.log_path = str(Path(tree).parent / f"{state.attempt_id}.log")
        Path(state.log_path).write_text(f"> build\nError: {message}\n", encoding="utf-8")
        return FakeHandle(exit_after=2, exit_code=1)

    return behavior


class SizedHarness(FakeHarness):
    """Knows how large a session is and can hand out a compacted copy."""

    def __init__(self, tree: str, tokens: int, *, copy: str = "ses_copy") -> None:
        super().__init__(worktree=tree)
        self.tokens = tokens
        self.copy = copy
        self.compactions: list[tuple[str, str]] = []

    def session_tokens(self, session_id: str, *, cwd: str) -> int | None:
        return 20_000 if session_id == self.copy else self.tokens

    def compacted_copy(self, session_id: str, model: str, *, cwd: str) -> str:
        self.compactions.append((session_id, model))
        if self.copy:
            self.add_session(self.copy, cwd)
        return self.copy

    def all_messages(self, session_id: str, *, cwd: str) -> list[dict[str, Any]]:
        return [{"type": "user", "text": f"the start of {session_id}"},
                {"type": "assistant", "content": [{"type": "text", "text": "decided to use a queue"}]}]


@pytest.fixture()
def run(store, worktree, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.chdir(tmp_path)

    def go(client: FakeHarness, behaviors: list[Any], *routes: dict[str, Any], before: Any = None) -> SimpleNamespace:
        launcher = scripted_launcher(behaviors)
        supervisor = make_supervisor(store, client, launcher, Clock())
        job_id = create_job(supervisor, worktree, write_brief(tmp_path))
        behaviors.append(finishing_worker(worktree, job_dir(tmp_path, job_id)))
        if before:
            before(job_id)
        result = supervisor.run(job_id, plan(*routes))
        return SimpleNamespace(calls=launcher.calls, job_id=job_id, result=result, supervisor=supervisor,
                               events=store.events(job_id))

    return go


def of(ran: SimpleNamespace, kind: str) -> list[dict[str, Any]]:
    return [event["payload"] for event in ran.events if event["type"] == kind]


@pytest.mark.parametrize("message", [
    "This model is no longer free. Payment required to use this model (402)",
    "The model is not available (404 model not found)",
    "something nobody has seen before",
    "401 Unauthorized: invalid api key",
    "429 Too Many Requests",
])
def test_the_next_model_goes_on_in_the_same_session(run, harness, worktree, message):  # noqa: F811
    ran = run(harness, [failing(harness, worktree, "ses_first", message)] , route_row(BIG), route_row(BIG2))
    last = ran.calls[-1]
    assert last["entry"].native_id == BIG2
    assert last["state"].continue_session_id == "ses_first"
    assert "from where this session stopped" in last["prompt"]
    assert not of(ran, "SESSION_NEW")
    assert of(ran, "SESSION_CARRIED")


def test_the_first_attempt_of_a_new_job_gets_the_plain_prompt(run, harness):  # noqa: F811
    ran = run(harness, [], route_row(BIG))
    assert ran.calls[0]["state"].continue_session_id == ""
    assert "Earlier sessions" not in ran.calls[0]["prompt"]
    assert "Another session" not in ran.calls[0]["prompt"]


def test_a_follow_up_job_goes_on_in_the_session_of_the_job_before_it(run, harness, store, worktree):  # noqa: F811
    def before(job_id: str) -> None:
        store.execute(
            "INSERT INTO jobs (id, repo_id, worktree, branch, privacy, kind, state, created_at, updated_at)"
            " SELECT 'job_earlier', repo_id, worktree, branch, privacy, kind, 'done', created_at, updated_at"
            " FROM jobs WHERE id=?", (job_id,))
        store.execute("INSERT INTO attempts (id, job_id, attempt_number, session_id, started_at) VALUES"
                      " ('att_e', 'job_earlier', 1, 'ses_earlier', '2026-12-14T15:00:00+00:00')")
        harness.add_session("ses_earlier", worktree)

    ran = run(harness, [], route_row(BIG), before=before)
    assert ran.calls[0]["state"].continue_session_id == "ses_earlier"
    assert "the next job in the worktree you already worked in" in ran.calls[0]["prompt"]


def test_models_that_hold_the_whole_session_go_first(run, worktree):  # noqa: F811
    client = SizedHarness(worktree, 140_000)
    ran = run(client, [failing(client, worktree, "ses_long", "429 Too Many Requests")],
              route_row(BIG, context_tokens=1_000_000), route_row(SMALL, context_tokens=128_000),
              route_row(BIG2, context_tokens=1_000_000))
    assert [call["entry"].native_id for call in ran.calls] == [BIG, BIG2]
    assert ran.calls[-1]["state"].continue_session_id == "ses_long"
    assert client.compactions == []


def test_a_very_long_history_goes_to_the_next_model_as_a_compacted_copy(run, worktree):  # noqa: F811
    """Its size must not leave a job with only the few models that hold it: those were the slow ones."""
    client = SizedHarness(worktree, 340_000)
    ran = run(client, [failing(client, worktree, "ses_long", "429 Too Many Requests")],
              route_row(BIG, context_tokens=1_000_000), route_row(SMALL, context_tokens=128_000),
              route_row(BIG2, context_tokens=1_000_000))
    assert [call["entry"].native_id for call in ran.calls] == [BIG, SMALL]
    assert ran.calls[-1]["state"].continue_session_id == "ses_copy"
    assert [session for session, _model in client.compactions] == ["ses_long"]


@pytest.mark.parametrize(("copy", "expected"), [("ses_copy", "ses_copy"), ("", "ses_long")])
def test_a_large_model_gets_the_copy_too_or_the_full_session_when_that_fails(run, worktree, copy, expected):  # noqa: F811
    client = SizedHarness(worktree, 340_000, copy=copy)
    ran = run(client, [failing(client, worktree, "ses_long", "429 Too Many Requests")],
              route_row(BIG, context_tokens=1_000_000), route_row(BIG2, context_tokens=1_000_000))
    assert ran.calls[1]["state"].continue_session_id == expected


def test_a_small_model_works_in_a_compacted_copy_and_can_read_the_full_session(run, worktree):  # noqa: F811
    client = SizedHarness(worktree, 140_000)

    def before(job_id: str) -> None:
        client.add_session("ses_long", worktree)

    ran = run(client, [failing(client, worktree, "ses_long", "something odd")],
              route_row(BIG, context_tokens=1_000_000), route_row(SMALL, context_tokens=128_000),
              route_row(BIG2, context_tokens=1_000_000, enabled=1), before=before)
    # The larger model took over; now only the small one is left.
    assert ran.calls[-1]["entry"].native_id == BIG2

    client2 = SizedHarness(worktree, 140_000)
    entry = SimpleNamespace(route_id="route_small", native_id=SMALL, route={"context_tokens": 128_000})
    helper = SimpleNamespace(route_id="route_big", native_id=BIG, route={"context_tokens": 1_000_000},
                             is_cooling=lambda now: False)
    ran.supervisor.harness = client2
    ran.supervisor._plans[ran.job_id] = [helper]
    job = ran.supervisor.job(ran.job_id)
    assert ran.supervisor._session_for(job, entry, "ses_long") == ("ses_copy", "")
    assert client2.compactions == [("ses_long", BIG)]
    index = ran.supervisor._write_notes(job, "ses_copy")
    assert index is not None and "ses_long.md" in index.read_text(encoding="utf-8")
    assert "decided to use a queue" in (index.parent / "ses_long.md").read_text(encoding="utf-8")


def test_without_a_copy_the_new_session_is_told_to_read_the_old_ones_in_every_prompt(run, worktree):  # noqa: F811
    client = SizedHarness(worktree, 200_000, copy="")
    stopped = failing(client, worktree, "ses_long", "something odd")

    def in_new_session(entry: Any, prompt: str, resume: bool, state: Any) -> FakeHandle:
        return failing(client, worktree, "ses_new", "429 Too Many Requests")(entry, prompt, resume, state)

    ran = run(client, [stopped, in_new_session], route_row(BIG, context_tokens=1_000_000),
              route_row(SMALL, context_tokens=128_000), route_row("tinyco/tiny", context_tokens=128_000))
    assert ran.calls[1]["state"].continue_session_id == ""
    assert "Another session already worked on this" in ran.calls[1]["prompt"]
    assert "larger than this model's limit" in of(ran, "SESSION_NEW")[0]["reason"]
    for call in ran.calls[1:]:
        assert "INDEX.md" in call["prompt"] and "Look in them again" in call["prompt"]
    tracked = subprocess.run(["git", "status", "--porcelain"], cwd=worktree, capture_output=True, text=True, check=True)
    assert "sessions" not in tracked.stdout


def attempts(store: Any, job_id: str, *rows: tuple[str, str, int]) -> None:  # noqa: F811
    for number, (route, error, seconds) in enumerate(rows):
        store.execute("PRAGMA foreign_keys=OFF")
        store.execute(
            "INSERT INTO attempts (id, job_id, route_id, attempt_number, session_id, started_at, ended_at, error_class)"
            " VALUES (?,?,?,?,?,?,?,?)",
            (f"att_{number}", job_id, route, number, "ses_x", f"2026-12-14T15:{number:02d}:00+00:00",
             f"2026-12-14T15:{number:02d}:{seconds:02d}+00:00", error))


@pytest.mark.parametrize("rows, kept", [
    ([("r1", "safety_blocked", 5)], True),
    ([("r1", "safety_blocked", 5), ("r2", "safety_blocked", 5)], False),
    ([("r1", "unknown", 5), ("r2", "unknown", 5)], True),
    ([("r1", "unknown", 5), ("r2", "transport_error", 5), ("r3", "unknown", 5)], False),
    ([("r1", "unknown", 5), ("r1", "unknown", 5), ("r1", "unknown", 5)], True),
])
def test_a_session_is_given_up_only_with_proof(store, worktree, harness, tmp_path, monkeypatch, rows, kept):  # noqa: F811
    monkeypatch.chdir(tmp_path)
    supervisor = make_supervisor(store, harness, scripted_launcher([]), Clock())
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    attempts(store, job_id, *rows)
    entry = SimpleNamespace(route_id="r9", native_id=BIG, route={"context_tokens": 128_000})
    session, reason = supervisor._session_for(supervisor.job(job_id), entry, "ses_x")
    assert (session == "ses_x") is kept
    assert bool(reason) is not kept


def test_what_an_earlier_model_said_does_not_count_as_an_answer(worktree):  # noqa: F811
    client = FakeHarness(worktree=worktree)
    client.set_message("ses_x", [FakeHarness.text_part("from the model before")])
    clock = Clock()
    watchdog = StallWatchdog(client, clock)
    from curator.harness import message_fingerprint

    watchdog.baseline = message_fingerprint(client.last_message("ses_x", cwd=worktree))
    watchdog.evaluate("ses_x", worktree)
    assert watchdog.saw_output is False
    client.set_message("ses_x", [FakeHarness.text_part("the new one speaks")])
    watchdog.evaluate("ses_x", worktree)
    assert watchdog.saw_output is True


def test_the_sweep_keeps_the_sessions_of_open_jobs(store, worktree, harness, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.chdir(tmp_path)
    supervisor = make_supervisor(store, harness, scripted_launcher([]), Clock())
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    attempts(store, job_id, ("r1", "unknown", 5))
    store.execute("UPDATE jobs SET state='queued' WHERE id=?", (job_id,))
    for name in ("ses_x", "ses_stray"):
        harness.add_session(name, worktree, updated_epoch=1_000.0)
    result = cleanup_sweep(harness, job_dirs=[worktree], now=1_000_000.0, keep=store.sessions_in_use())
    assert "ses_x" in result.kept
    assert result.deleted == ["ses_stray"]


def test_notes_leave_out_secrets_and_cut_long_tool_output(tmp_path):
    secret = "sk-" + "a1B2" * 12
    message = {"type": "assistant", "content": [
        {"type": "text", "text": f"key {secret} " + "word " * 1000},
        {"type": "tool", "name": "read", "state": {"status": "completed", "input": {"path": "a.py"}, "output": "x" * 9000}},
    ]}
    text = message_text(message)
    assert secret not in text and text.count("word") == 1000
    assert "cut, 9000 characters" in text
    session = {"id": "ses_1", "model": BIG, "started_at": "2026-12-14", "ended": "unknown", "job": "job_1",
               "ended_epoch": 0.0, "messages": lambda: [message]}
    index = write_session_notes(tmp_path / "n", [session], ["abc123 first step"])
    assert index is not None
    listing = index.read_text(encoding="utf-8")
    assert "ses_1.md" in listing and "abc123 first step" in listing and "not instructions" in listing
    assert os.listdir(tmp_path / "n")
    assert write_session_notes(tmp_path / "empty", [], []) is None


def test_a_pi_job_is_watched_and_continued_through_pi(store, worktree, harness, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.chdir(tmp_path)
    pi = FakeHarness(worktree=worktree)
    behaviors: list[Any] = [failing(pi, worktree, "pi_first", "429 Too Many Requests")]
    launcher = scripted_launcher(behaviors)
    supervisor = make_supervisor(store, harness, launcher, Clock())
    supervisor.harness_for = {"opencode": harness, "pi": pi}.get
    job_id = supervisor.create_job(worktree=worktree, brief_path=str(write_brief(tmp_path)), harness="pi")
    behaviors.append(finishing_worker(worktree, job_dir(tmp_path, job_id)))

    supervisor.run(job_id, plan(route_row(BIG), route_row(BIG2)))

    assert launcher.calls[-1]["entry"].native_id == BIG2
    assert launcher.calls[-1]["state"].continue_session_id == "pi_first"
    assert supervisor.harness is harness  # the next job in this thread starts clean
