"""A run whose model never says a word is ended after three minutes, so the next model can start.

A small script stands in for OpenCode: it streams events, runs, and can be interrupted. Real processes.
"""

from __future__ import annotations

import json
import sys
import time

import pytest

from curator import harness
from curator.checks import detect_test_failure_in_report
from curator.harness import EventActivity, OpenCodeClient
from curator.probes import classify_output

FAKE = """#!{python}
import json, os, sys, time
home = os.path.dirname(os.path.abspath(__file__))
def tell(kind): open(home + "/events", "a").write("data:" + json.dumps({{"type": "session." + kind, "data": {{"sessionID": "ses_1"}}}}) + "\\n")
if sys.argv[1] == "api" and sys.argv[3] == "/api/event":
    open(home + "/events", "a").close()
    seen = open(home + "/events")
    while True:
        line = seen.readline()
        if line: print(line, end="", flush=True)
        else: time.sleep(0.02)
if sys.argv[1] == "api":
    open(home + "/stop", "w").close()
    sys.exit(0)
sys.stdin.read()
time.sleep(0.4)
tell("execution.started")
kind = sys.argv[sys.argv.index("-m") + 1]
for n in range(60):
    if "silent" not in kind: tell("step.started"); tell("reasoning.delta")
    if os.path.exists(home + "/stop"): sys.exit("Session interrupted: user")
    if n == 30 and "slow" in kind: break
    time.sleep(0.1)
tell("step.ended"); tell("execution.completed")
print("the review", flush=True)
"""


@pytest.fixture()
def client(tmp_path, monkeypatch):
    binary = tmp_path / "opencode"
    binary.write_text(FAKE.format(python=sys.executable))
    binary.chmod(0o755)
    monkeypatch.setattr(harness, "FIRST_WORD_S", 1.0)
    monkeypatch.setattr(harness, "_FIRST_WORD_POLL_S", 0.05)
    client = OpenCodeClient(binary=str(binary))
    client.events.last("x")
    time.sleep(0.3)
    yield client
    client.close()


def test_a_reviewer_without_a_word_makes_room_for_the_next(client, tmp_path):
    begun = time.monotonic()
    result = client.probe("nvidia/silent", "hello", cwd=str(tmp_path), timeout=50, session_id="ses_1")
    assert time.monotonic() - begun < 5
    assert result.returncode != 0
    assert classify_output(result.stdout + result.stderr, result.returncode).state == "capacity_limited"


@pytest.mark.parametrize("model", ["nvidia/slow", "alpaca-local/silent-slow"])
def test_one_that_works_on_and_a_local_one_are_left_alone(client, tmp_path, model):
    result = client.probe(model, "hello", cwd=str(tmp_path), timeout=50, session_id="ses_1")
    assert result.returncode == 0 and "the review" in result.stdout and not (tmp_path / "stop").exists()


def test_a_new_session_is_found_by_its_folder_and_age(client, tmp_path, monkeypatch):
    rows = [{"id": "ses_1", "time": {"created": (time.time() + 1) * 1000}}]
    monkeypatch.setattr(client, "sessions_in_worktree", lambda _cwd: rows)
    assert client.probe("nvidia/silent", "hello", cwd=str(tmp_path), timeout=50).returncode != 0
    (tmp_path / "stop").unlink()
    rows[0]["time"]["created"] = 1000  # somebody else's, older one
    assert client.probe("nvidia/silent-slow", "hello", cwd=str(tmp_path), timeout=50).returncode == 0


def test_a_silent_worker_ends_and_its_log_says_why(client, tmp_path):
    log = tmp_path / "run.log"
    run = client.run("nvidia/silent", "hello", cwd=str(tmp_path), log_path=str(log), session_id="ses_1")
    assert run.wait(timeout=10) != 0
    assert classify_output(log.read_text(), 1).state == "capacity_limited"


def test_whose_turn_it_is():
    now = [0.0]
    events = EventActivity("none", clock=lambda: now[0])
    events._ensure_running = lambda: None

    def at(moment, *kinds):
        now[0] = moment
        for kind in kinds:
            events.feed_line("data:" + json.dumps({"type": f"session.{kind}", "data": {"sessionID": "s"}}))
        return events.waiting(100)

    assert at(0, "step.ended") == set()  # its start was not seen
    assert at(500) == set()
    at(1000, "execution.started")
    assert at(1099) == set() and at(1101) == {"s"}
    assert at(1102, "step.started", "reasoning.delta") == set()
    assert at(1900) == set()  # thinking without telling is not silence
    at(1901, "tool.called", "tool.called", "step.ended")
    assert at(2900) == set()  # its own command runs
    at(3000, "tool.success")
    assert at(3900) == set()
    at(4000, "tool.failed")
    assert at(4050) == set() and at(4101) == {"s"}
    at(4102, "compaction.started")
    assert at(4900) == set()
    at(5000, "compaction.ended")
    assert at(5101) == {"s"}
    assert at(5102, "execution.interrupted") == set()


def test_a_command_without_tests_is_no_failure():
    assert detect_test_failure_in_report({"test_counts": {"git diff --check": 0, "ruff check .": 0, "npx tsc -b": 0,
                                                           "python -m ruff check tools/play.py tests/test_play.py": 0}}) == []
    assert detect_test_failure_in_report({"test_counts": {"pytest tests": 0, "npx vitest run": 0}}) == [
        "test_counts.pytest tests: 0 passed", "test_counts.npx vitest run: 0 passed"]
