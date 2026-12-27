"""Pi for every model that works with it, OpenCode for the rest."""
from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from curator.pi_client import PiClient
from curator.pi_first import ASK_AGAIN_S, PiFirst
from curator.store import Store
from tests.curator_fakes import FakeHarness, init_worktree, route_row
from tests.test_curator_supervisor import (
    Clock,
    FakeHandle,
    create_job,
    event_types,
    finishing_worker,
    job_dir,
    make_supervisor,
    scripted_launcher,
    write_brief,
)

REFUSAL = 'Error: 429: {"type":"FreeUsageLimitError","message":"Free usage limit reached. Free models work in OpenCode (https://opencode.ai)"}'
PI_SESSION = "0199aaaa-bbbb-7ccc-8ddd-eeeeffff0000"


@pytest.fixture
def store(tmp_path):
    store = Store(tmp_path / "curator.db")
    yield store
    store.close()


@pytest.fixture
def worktree(tmp_path):
    return init_worktree(tmp_path / "wt")


def failing(session: str, message: str, holder: FakeHarness, worktree: str) -> Any:
    def behavior(entry: Any, prompt: str, resume: bool, state: Any) -> FakeHandle:
        holder.add_session(session, worktree, updated_epoch=state.started_at + 1)  # by the clock of the test
        holder.set_message(session, [FakeHarness.text_part("working")])
        state.log_path = str(Path(worktree).parent / f"{state.attempt_id}.log")
        Path(state.log_path).write_text(message + "\n", encoding="utf-8")
        return FakeHandle(exit_after=2, exit_code=1)

    return behavior


def run(store, worktree, tmp_path, both, behaviors, routes, monkeypatch, harness="opencode"):
    monkeypatch.chdir(tmp_path)
    launcher = scripted_launcher(behaviors)
    supervisor = make_supervisor(store, both.opencode, launcher, Clock())
    supervisor.harness_for = {"opencode": both, "pi": both.pi}.get
    job_id = create_job(supervisor, worktree, write_brief(tmp_path))
    store.execute("UPDATE jobs SET harness=? WHERE id=?", (harness, job_id))
    behaviors.append(finishing_worker(worktree, job_dir(tmp_path, job_id)))
    plan = SimpleNamespace(ranked=[SimpleNamespace(route=route) for route in routes])
    return supervisor.run(job_id, plan), job_id, launcher.calls


def test_a_model_that_refuses_pi_goes_on_in_opencode_at_once(store, worktree, tmp_path, monkeypatch):
    both = PiFirst(FakeHarness(worktree), FakeHarness(worktree), store)
    route = route_row("opencode/iceman-free")
    result, job_id, calls = run(store, worktree, tmp_path, both, [failing(PI_SESSION, REFUSAL, both.pi, worktree)], [route], monkeypatch)
    assert result["status"] == "awaiting_review"
    assert [call["entry"].native_id for call in calls] == ["opencode/iceman-free"] * 2
    assert calls[1]["state"].continue_session_id == ""  # OpenCode cannot open Pi's session
    assert both.for_model("opencode/iceman-free") == "opencode"
    events = event_types(store, job_id)
    assert "MODEL_REFUSES_PI" in events and "ROUTE_FALLTHROUGH" not in events
    assert not store.fetchall("SELECT 1 FROM route_health WHERE cooldown_until IS NOT NULL")


def test_a_pi_job_skips_models_that_refuse_pi(store, worktree, tmp_path, monkeypatch):
    both = PiFirst(FakeHarness(worktree), FakeHarness(worktree), store)
    both.refuse("opencode/known-free", REFUSAL)
    routes = [route_row("opencode/known-free"), route_row("opencode/iceman-free"), route_row("freepi/deepseek-v4.1-flash")]
    result, _job, calls = run(store, worktree, tmp_path, both, [failing(PI_SESSION, REFUSAL, both.pi, worktree)], routes, monkeypatch, "pi")
    assert result["status"] == "awaiting_review"
    assert [call["entry"].native_id for call in calls] == ["opencode/iceman-free", "freepi/deepseek-v4.1-flash"]


def test_a_used_up_model_is_no_refusal_of_pi(store, worktree, tmp_path, monkeypatch):
    both = PiFirst(FakeHarness(worktree), FakeHarness(worktree), store)
    routes = [route_row("openrouter/a/b:free"), route_row("freepi/deepseek-v4.1-flash")]
    message = 'Error: 429: {"message":"b is temporarily rate-limited upstream. Please retry shortly"}'
    result, job_id, calls = run(store, worktree, tmp_path, both, [failing(PI_SESSION, message, both.pi, worktree)], routes, monkeypatch)
    assert result["status"] == "awaiting_review"
    assert both.takes_pi("openrouter/a/b:free")
    assert "ROUTE_FALLTHROUGH" in event_types(store, job_id)
    assert calls[1]["state"].continue_session_id == PI_SESSION  # both run in Pi: one session goes on


def test_the_newest_session_of_the_right_harness_goes_on(store, worktree, tmp_path, monkeypatch):
    both = PiFirst(FakeHarness(worktree), FakeHarness(worktree), store)
    both.refuse("opencode/one-free", REFUSAL)
    both.refuse("opencode/two-free", REFUSAL)
    busy = "Error: Free model capacity is limited right now. Retry shortly"
    behaviors = [failing("ses_1", busy, both.opencode, worktree), failing(PI_SESSION, busy, both.pi, worktree)]
    routes = [route_row("opencode/one-free"), route_row("freepi/deepseek-v4.1-flash"), route_row("opencode/two-free")]
    _result, _job, calls = run(store, worktree, tmp_path, both, behaviors, routes, monkeypatch)
    assert [call["state"].continue_session_id for call in calls] == ["", "", "ses_1"]


def test_the_choice_can_be_turned_off_and_a_refusal_is_forgotten(store):
    clock = SimpleNamespace(now=1000.0)
    both = PiFirst(FakeHarness(), FakeHarness(), store, clock=lambda: clock.now)
    assert both.for_model("freepi/x") == "pi"
    both.refuse("freepi/x", "why")
    assert both.for_model("freepi/x") == "opencode"
    clock.now += ASK_AGAIN_S + 1
    assert both.for_model("freepi/x") == "pi"
    store.maintenance_set("pi_first", "0")
    assert both.for_model("freepi/x") == "opencode"


def test_everything_about_a_session_goes_to_its_holder(store):
    both = PiFirst(FakeHarness(), FakeHarness(), store)
    both.interrupt_session(PI_SESSION, cwd="/x")
    both.interrupt_session("ses_1", cwd="/x")
    assert (both.pi.interrupted, both.opencode.interrupted) == ([PI_SESSION], ["ses_1"])


def fake_pi(tmp_path: Path, last: list[dict[str, Any]], extra: str = "") -> Path:
    program = tmp_path / "pi"
    program.write_text(f"""#!{sys.executable}
import json, os, sys
{extra}
for line in sys.stdin:
    row = json.loads(line)
    print(json.dumps({{"type": "response", "id": row.get("id"), "command": row["type"], "success": True,
                      "data": {{"sessionId": "{PI_SESSION}", "isStreaming": False, "pendingMessageCount": 0}}}}), flush=True)
    if row["type"] == "prompt":
        for message in json.loads({json.dumps(json.dumps(last))}):
            print(json.dumps({{"type": "message_end", "message": message}}), flush=True)
""")
    program.chmod(program.stat().st_mode | stat.S_IXUSR)
    return program


@pytest.mark.parametrize(("last", "code"), [
    ([{"role": "assistant", "stopReason": "error", "errorMessage": "429: slow\ndown"}], 1),
    ([{"role": "assistant", "stopReason": "error", "errorMessage": "429"}, {"role": "assistant", "stopReason": "stop"}], 0),
])
def test_a_refused_run_does_not_count_as_finished(tmp_path, last, code):
    log = tmp_path / "a.log"
    client = PiClient(binary=str(fake_pi(tmp_path, last)), agent_dir=tmp_path / "agent", sessions_dir=tmp_path / "sessions")
    handle = client.run("freepi/x", "go", cwd=str(tmp_path), log_path=str(log))
    assert handle.wait(timeout=30) == code
    assert handle.poll() == code
    assert ("Error: 429: slow down" in log.read_text()) is (code == 1)


def test_a_prompt_that_is_not_accepted_is_a_refusal_too(tmp_path):
    program = fake_pi(tmp_path, [])
    program.write_text(program.read_text().replace('"success": True', '"success": row["type"] != "prompt", "error": "No API key found for x"'))
    client = PiClient(binary=str(program), agent_dir=tmp_path / "agent", sessions_dir=tmp_path / "sessions")
    log = tmp_path / "a.log"
    assert client.run("x/y", "go", cwd=str(tmp_path), log_path=str(log)).wait(timeout=30) == 1
    assert "No API key found for x" in log.read_text()


@pytest.mark.skipif(sys.platform != "linux", reason="Landlock is a part of Linux")
def test_pi_as_a_whole_stays_in_the_folder_of_its_job(tmp_path, monkeypatch):
    # /tmp is open to every job, so the trial needs a place outside it.
    base = Path(os.environ.get("CURATOR_CONFINE_TEST_DIR") or Path.home()) / f"pi-first-{os.getpid()}"
    job, other = base / "jobs" / "one", base / "jobs" / "two"
    for folder in (job, other, base / "agent"):
        folder.mkdir(parents=True)
    monkeypatch.setenv("CURATOR_WORKTREE_ROOTS", str(base / "jobs"))
    monkeypatch.setenv("CURATOR_TOKEN", "made-up")
    (base / "agent" / "auth.json").write_text("{}")
    tries = f"""
said = {{"token": "CURATOR_TOKEN" in os.environ}}
for name in ("{job}/a", "{base}/agent/sessions/a", "{other}/a", "{base}/agent/auth.json", "{base}/agent/settings.json"):
    try:
        open(name, "w").write("x"); said[name] = True
    except OSError:
        said[name] = False
os.mkdir("{base}/agent/auth.json.lock")
os.rmdir("{base}/agent/auth.json.lock")
open("{job}/said.json", "w").write(json.dumps(said))
"""
    try:
        client = PiClient(binary=str(fake_pi(tmp_path, [], tries)), agent_dir=base / "agent", sessions_dir=base / "agent" / "sessions")
        client.run("freepi/x", "go", cwd=str(job)).wait(timeout=30)
        assert list(json.loads((job / "said.json").read_text()).values()) == [False, True, True, False, False, False]
    finally:
        import shutil

        shutil.rmtree(base)


def test_pi_first_routes_watch_reads_and_hints_to_pi_for_pi_sessions(tmp_path):
    """Watch hints for Pi UUID sessions must go to Pi, not fail HTTP 400 on OpenCode."""
    store = Store(tmp_path / "curator.db")
    calls: list[tuple[str, str, str]] = []

    class _FakeHarness:
        def __init__(self, name: str) -> None:
            self.name = name

        def recent_messages(self, session_id: str, *, cwd: str, limit: int = 80):
            calls.append((self.name, "recent_messages", session_id))
            return []

        def send_synthetic_message(self, session_id: str, *, cwd: str, text: str, **kwargs):
            calls.append((self.name, "send_synthetic_message", session_id))
            return True

    both = PiFirst(_FakeHarness("opencode"), _FakeHarness("pi"), store)
    pi_id = "01a2b60a-3e11-75fe-bd64-1958ba48bf75"
    oc_id = "ses_d4a888bc3ffeRgUzh7KCRzmEuS"
    both.recent_messages(pi_id, cwd=str(tmp_path))
    both.send_synthetic_message(pi_id, cwd=str(tmp_path), text="check test port")
    both.recent_messages(oc_id, cwd=str(tmp_path))
    both.send_synthetic_message(oc_id, cwd=str(tmp_path), text="check test port")
    assert calls == [
        ("pi", "recent_messages", pi_id),
        ("pi", "send_synthetic_message", pi_id),
        ("opencode", "recent_messages", oc_id),
        ("opencode", "send_synthetic_message", oc_id),
    ]


def test_concurrent_jobs_sharing_route_never_steal_or_interrupt_each_others_session(tmp_path):
    """Two jobs sharing one route_id must never inherit or quiesce each other's session."""
    from curator.router import PlanEntry
    from curator.supervisor import Supervisor

    interrupted: list[tuple[str, str]] = []

    class _FakeHarness:
        def interrupt_session(self, session_id: str, *, cwd: str) -> bool:
            interrupted.append((session_id, cwd))
            return True

    store = Store(tmp_path / "curator.db")
    sup = Supervisor(store, _FakeHarness(), lambda *a, **k: None)
    route = {"id": "route_shared", "native_id": "nvidia/poolside/laguna-xs-2.1"}
    entry_a = PlanEntry(route=route, provider="nvidia")
    entry_b = PlanEntry(route=route, provider="nvidia")

    # Job A recorded its session on the shared route, then Job B overwrote _last_session[route_id].
    entry_a.last_session_id = "01a2b62e-e45d-7a40-9b4d-1a9e21b0bf26"
    entry_a.last_worktree = "/wt/weather"
    sup._last_session_by_job[("job_a", "route_shared")] = (entry_a.last_session_id, "/wt/weather")

    entry_b.last_session_id = "01a2b63c-9adc-764b-be7c-bc482cece83b"
    entry_b.last_worktree = "/wt/mailcow"
    sup._last_session_by_job[("job_b", "route_shared")] = (entry_b.last_session_id, "/wt/mailcow")
    sup._last_session["route_shared"] = (entry_b.last_session_id, "/wt/mailcow")

    assert sup._own_last_session("job_a", entry_a, "/wt/weather") == entry_a.last_session_id
    assert sup._own_last_session("job_b", entry_b, "/wt/mailcow") == entry_b.last_session_id
    # A third job with no session yet on this route gets "" rather than MailCow's session.
    entry_c = PlanEntry(route=route, provider="nvidia")
    assert sup._own_last_session("job_c", entry_c, "/wt/other") == ""

    # Quiescing Job A interrupts Job A's session only, never Job B's.
    sup.interrupt_last_session(entry_a)
    assert interrupted == [(entry_a.last_session_id, "/wt/weather")]
