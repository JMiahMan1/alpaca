"""A model that started answering then froze is interrupted quickly.

The three cases the brief names: a first token followed by silence with no tool
running is a stall after 60 seconds; a running tool is not touched; waiting for
a first word is not touched.
"""

from __future__ import annotations

from typing import Any

from curator.supervisor import POST_FIRST_TOKEN_STALL_S, STALL_SECS, StallWatchdog, WatchDecision
from tests.curator_fakes import Clock


def _msg(*, first_token: bool, parts: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    time_data: dict[str, Any] = {"created": 1_000_000}
    if first_token:
        time_data["firstToken"] = 1_001_000
    return {"id": "m1", "time": time_data, "parts": parts or [{"type": "text", "text": "hello"}]}


def test_frozen_after_first_token_stalls_after_60s_without_tool(tmp_path):
    class Client:
        def last_message(self, session_id: str, *, cwd: str) -> dict[str, Any] | None:
            return _msg(first_token=True)

    clock = Clock()
    watchdog = StallWatchdog(Client(), clock, stall_secs=STALL_SECS)
    watchdog.evaluate("ses_1", str(tmp_path))
    clock.advance(POST_FIRST_TOKEN_STALL_S + 1)
    decision = watchdog.evaluate("ses_1", str(tmp_path))
    assert decision is WatchDecision.STALL
    assert watchdog.frozen_after_first_token is True
    diagnosis = watchdog.diagnosis()
    assert diagnosis is not None
    assert diagnosis.quiet_s >= POST_FIRST_TOKEN_STALL_S
    assert diagnosis.quiet_s < STALL_SECS


def test_running_tool_is_not_touched_even_after_first_token(tmp_path):
    class Client:
        def last_message(self, session_id: str, *, cwd: str) -> dict[str, Any] | None:
            # A shell tool is still running: this is healthy work.
            return {
                "id": "m1",
                "time": {"created": 1_000_000, "firstToken": 1_001_000},
                "parts": [
                    {"type": "text", "text": "running tests"},
                    {"type": "tool", "tool": "bash", "state": {"status": "running", "time": {"start": clock_ms}}},
                ],
            }

    clock = Clock()
    clock_ms = clock() * 1000

    class Client2:
        def last_message(self, session_id: str, *, cwd: str) -> dict[str, Any] | None:
            return {
                "id": "m1",
                "time": {"created": 1_000_000, "firstToken": 1_001_000},
                "parts": [
                    {"type": "text", "text": "running tests"},
                    {"type": "tool", "tool": "bash", "state": {"status": "running", "time": {"start": clock() * 1000 - 5000}}},
                ],
            }

        def running_background_shells(self, session_id: str, *, cwd: str) -> list[dict[str, Any]]:
            return []

    watchdog = StallWatchdog(Client2(), clock, stall_secs=STALL_SECS)
    watchdog.evaluate("ses_1", str(tmp_path))
    decisions = []
    for _ in range(5):
        clock.advance(POST_FIRST_TOKEN_STALL_S + 1)
        decisions.append(watchdog.evaluate("ses_1", str(tmp_path)))
    # Never stalled; the running tool is exempt.
    assert WatchDecision.STALL not in decisions
    assert watchdog.frozen_after_first_token is False
    assert all(d in (WatchDecision.EXEMPT_TOOL, WatchDecision.PROGRESS) for d in decisions)


def test_waiting_for_first_word_is_not_touched_by_60s_rule(tmp_path):
    class Client:
        def last_message(self, session_id: str, *, cwd: str) -> dict[str, Any] | None:
            # No firstToken: the model is still thinking / waiting to answer.
            return {"id": "m1", "time": {"created": 1_000_000}, "parts": []}

        def running_background_shells(self, session_id: str, *, cwd: str) -> list[dict[str, Any]]:
            return []

    clock = Clock()
    watchdog = StallWatchdog(Client(), clock, stall_secs=STALL_SECS)
    watchdog.evaluate("ses_1", str(tmp_path))
    decisions = []
    for _ in range(4):
        clock.advance(POST_FIRST_TOKEN_STALL_S + 10)
        decisions.append(watchdog.evaluate("ses_1", str(tmp_path)))
    # Before the normal stall window this must not be treated as frozen-after-first-token.
    assert WatchDecision.STALL not in decisions
    assert watchdog.frozen_after_first_token is False

def test_completed_message_is_not_frozen_after_first_token(tmp_path):
    class Client:
        def last_message(self, session_id: str, *, cwd: str) -> dict[str, Any] | None:
            # First token arrived and the message is already complete: silence is normal.
            return {
                "id": "m1",
                "time": {"created": 1_000_000, "firstToken": 1_001_000, "completed": 1_005_000},
                "parts": [{"type": "text", "text": "done"}],
            }

        def running_background_shells(self, session_id: str, *, cwd: str) -> list[dict[str, Any]]:
            return []

    clock = Clock()
    watchdog = StallWatchdog(Client(), clock, stall_secs=STALL_SECS)
    watchdog.evaluate("ses_1", str(tmp_path))
    decisions = []
    for _ in range(4):
        clock.advance(POST_FIRST_TOKEN_STALL_S + 10)
        decisions.append(watchdog.evaluate("ses_1", str(tmp_path)))
    # A completed message must not trigger the 60s frozen-after-first-token path.
    assert WatchDecision.STALL not in decisions
    assert watchdog.frozen_after_first_token is False
