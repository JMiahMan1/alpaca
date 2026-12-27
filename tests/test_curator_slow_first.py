"""Slow first word detection tests for the curator supervisor."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from curator.router import Router
from curator.store import Store
from curator.supervisor import (
    Supervisor,
    SupervisorConfig,
    first_word_wait_s,
    steady_first_word_s,
    steps_slow_first_word,
)
from tests.curator_fakes import (
    Clock,
    FakeHandle,
    FakeHarness,
    commit_file,
    init_worktree,
    route_row,
    scripted_launcher,
    write_worker_report,
)


def test_first_word_wait_s_with_first_token() -> None:
    """Test first_word_wait_s when firstToken is present."""
    now = 10000.0
    msg = {"type": "assistant", "time": {"created": 0.0, "firstToken": 15000.0}}
    # Wait = (firstToken - created) / 1000 = (15000 - 0) / 1000 = 15s
    assert first_word_wait_s(msg, now) == 15.0


def test_first_word_wait_s_without_first_token() -> None:
    """Test first_word_wait_s when firstToken is absent (still waiting)."""
    now = 10000.0
    msg = {"type": "assistant", "time": {"created": 5000.0}}  # created at 5s
    # Wait = now - created_s = 10000 - 5 = 9995s
    result = first_word_wait_s(msg, now)
    assert result == 9995.0


def test_first_word_wait_s_no_time_data() -> None:
    """Test first_word_wait_s with no time data."""
    now = 10000.0
    assert first_word_wait_s(None, now) == 0.0
    assert first_word_wait_s({}, now) == 0.0


def test_steps_slow_first_word_two_slow() -> None:
    """Test steps_slow_first_word with two slow steps exceeding threshold."""
    now = 10000.0
    threshold = 90  # 90 seconds
    # Two steps each waited 100s (firstToken at created - 100000ms)
    messages = [
        {"type": "user", "text": "test"},
        {"type": "assistant", "time": {"created": 0.0, "firstToken": 100000.0}},  # wait 100s
        {"type": "user", "text": "continue"},
        {"type": "assistant", "time": {"created": 5000.0, "firstToken": 105000.0}},  # wait 100s
    ]
    count, wait1, wait2 = steps_slow_first_word(messages, now, threshold)
    assert count == 2  # Both exceed 90s threshold
    assert wait1 == 100.0
    assert wait2 == 100.0


def test_steps_slow_first_word_one_slow() -> None:
    """Test steps_slow_first_word with only one slow step."""
    now = 10000.0
    threshold = 90
    messages = [
        {"type": "user", "text": "test"},
        {"type": "assistant", "time": {"created": 0.0, "firstToken": 100000.0}},  # wait 100s
        {"type": "user", "text": "continue"},
        {"type": "assistant", "time": {"created": 5000.0, "firstToken": 8000.0}},  # wait only 3s
    ]
    count, _wait1, _wait2 = steps_slow_first_word(messages, now, threshold)
    assert count == 1  # Only first step exceeds 90s


def test_steps_slow_first_word_few_steps() -> None:
    """Test steps_slow_first_word with fewer than 2 assistant steps."""
    now = 10000.0
    threshold = 90
    messages = [
        {"type": "assistant", "time": {"created": 0.0, "firstToken": 200000.0}},  # wait 200s
    ]
    count, _wait1, _wait2 = steps_slow_first_word(messages, now, threshold)
    assert count == 0  # Fewer than 2 steps


def test_steps_slow_first_word_no_assistant() -> None:
    """Test steps_slow_first_word with no assistant messages."""
    now = 10000.0
    threshold = 90
    messages = [
        {"type": "user", "text": "test"},
        {"type": "user", "text": "more user"},
    ]
    count, _wait1, _wait2 = steps_slow_first_word(messages, now, threshold)
    assert count == 0  # No assistant steps


# ---------------------------------------------------------------------------
# Behavioural supervisor tests (fake session store + fake clock)
# ---------------------------------------------------------------------------

MODEL_A = "opencode/slow-model-free"
MODEL_B = "opencode/fast-model-free"
MODEL_C = "opencode/third-model-free"


@pytest.fixture
def store(tmp_path):
    store = Store(tmp_path / "curator.db")
    yield store
    store.close()


@pytest.fixture
def worktree(tmp_path):
    return init_worktree(tmp_path / "wt")


def _seed_route(store: Store, route: dict[str, Any]) -> None:
    from tests.curator_fakes import seed_route

    seed_route(
        store,
        str(route["id"]),
        provider_id=str(route["provider_id"]),
        native_id=str(route["native_id"]),
        model_id=str(route["model_id"]),
        free=1 if route.get("free", True) else 0,
        privacy_class=route.get("privacy_class", "hosted"),
        access_type=route.get("access_type", "api"),
        context_tokens=route.get("context_tokens", 131072),
        tool_support=route.get("tool_support", 1),
        quota_group=route.get("quota_group"),
        concurrency_group=route.get("concurrency_group"),
    )


def _make_supervisor(store: Store, harness: FakeHarness, launcher: Any, clock: Clock, **overrides: Any) -> Supervisor:
    config = SupervisorConfig(poll_s=60, **overrides)
    return Supervisor(
        store,
        harness,
        launcher,
        router=Router(sleep=lambda _seconds: None),
        clock=clock,
        sleep=lambda seconds: clock.advance(seconds),
        config=config,
    )


def _create_job(supervisor: Supervisor, worktree: str, tmp_path: Path) -> str:
    brief = tmp_path / "brief.md"
    brief.write_text("fix the parser\n", encoding="utf-8")
    return supervisor.create_job(worktree=worktree, brief_path=str(brief), kind="backend_agentic")


def _selection(*routes: dict[str, Any], requested_native_id: str | None = None) -> Any:
    ranked = [SimpleNamespace(route=route) for route in routes]
    constraints = SimpleNamespace(requested_native_id=requested_native_id)
    return SimpleNamespace(ranked=ranked, constraints=constraints)


def _job_dir(tmp_path: Path, job_id: str) -> Path:
    return tmp_path / "data" / "curator" / "jobs" / job_id


def _slow_messages(now: float, count: int = 2, *, waiting_last: bool = False) -> list[dict[str, Any]]:
    """Assistant messages whose first-word waits are over 90s."""
    msgs: list[dict[str, Any]] = [{"type": "user", "text": "go"}]
    for i in range(count):
        created_ms = int((now + 1 + i * 10) * 1000)
        if waiting_last and i == count - 1:
            msgs.append({"type": "assistant", "time": {"created": created_ms}})
        else:
            msgs.append({"type": "assistant", "time": {"created": created_ms, "firstToken": created_ms + 120_000}})
        msgs.append({"type": "user", "text": f"next {i}"})
    return msgs


def _finishing(entry: Any, prompt: str, resume: bool, state: Any, *, worktree: str, report_dir: Path, name: str = "") -> FakeHandle:
    def on_poll(polls: int) -> int | None:
        if polls < 2:
            return None
        fname = name or f"fix_{report_dir.name}_{polls}.py"
        sha = commit_file(worktree, fname, f"print('fixed:{fname}:{report_dir.name}')\n", f"Curator: supervised fix {fname}")
        write_worker_report(report_dir, commit_sha=sha)
        return 0
    return _PollHandle(on_poll)


class _PollHandle:
    def __init__(self, on_poll):
        self.on_poll = on_poll
        self.polls = 0
        self._final = None
        self.terminated = False
        self.exit_code = 0

    def poll(self):
        if self._final is not None:
            return self._final
        self.polls += 1
        code = self.on_poll(self.polls)
        if code is not None:
            self._final = code
        return code

    def wait(self, timeout=None):
        return self._final if self._final is not None else self.exit_code

    def terminate(self):
        self.terminated = True


def test_two_slow_steps_rotate_to_next_route_and_keep_session(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock(start=10000.0)
    worktree = init_worktree(tmp_path / "wt")
    harness = FakeHarness(worktree=worktree)
    store = Store(tmp_path / "curator.db")
    try:
        route_a = route_row(MODEL_A, free=1, privacy_class="hosted", access_type="api")
        route_b = route_row(MODEL_B, free=1, privacy_class="hosted", access_type="api")
        _seed_route(store, route_a)
        _seed_route(store, route_b)

        behaviors = []

        def slow_then_hang(entry, prompt, resume, state):
            harness.add_session("ses_slow", worktree)
            harness.chat_history["ses_slow"] = _slow_messages(clock.now, count=2)
            return FakeHandle(exit_after=None)

        def finish(entry, prompt, resume, state):
            return _finishing(entry, prompt, resume, state, worktree=worktree, report_dir=_job_dir(tmp_path, job_id))

        behaviors.extend([slow_then_hang, finish])
        launcher = scripted_launcher(behaviors)
        supervisor = _make_supervisor(store, harness, launcher, clock)
        job_id = _create_job(supervisor, worktree, tmp_path)

        result = supervisor.run(job_id, _selection(route_a, route_b))

        assert result["status"] == "awaiting_review"
        # Rotated to the second route.
        assert launcher.calls[1]["entry"].native_id == MODEL_B
        # Same session carried over.
        assert launcher.calls[1]["state"].continue_session_id == "ses_slow"
        # SLOW_ROUTE event recorded with waits.
        slow_events = [e for e in store.events(job_id) if e["type"] == "SLOW_ROUTE"]
        assert len(slow_events) == 1
        data = slow_events[0]["payload"]
        assert data["native_id"] == MODEL_A
        assert data["session_id"] == "ses_slow"
        assert data["wait1_s"] > 90
        assert data["wait2_s"] > 90
        # Route A cooled in memory (plan entry) and in store.
        assert launcher.calls[0]["entry"].cooldown_until > clock.now
        row = store.fetchone("SELECT cooldown_until, last_failure_at, updated_at FROM route_health WHERE route_id=?", (route_a["id"],))
        assert row is not None and row["cooldown_until"]
        # Cooldown deadline is in the future; timestamps reflect real clock time (not the deadline).
        from curator.store import iso_to_epoch
        cooldown_until = iso_to_epoch(row["cooldown_until"])
        assert cooldown_until is not None and cooldown_until > clock.now
        assert row["last_failure_at"] is not None
        last_failure_at = iso_to_epoch(row["last_failure_at"])
        assert last_failure_at is not None
        assert abs(last_failure_at - clock.now) < 120
        assert abs(last_failure_at - cooldown_until) > 800
        # Slow rotation is not a scored failure: no fallthrough counters and no failed health class.
        fallthroughs = [e for e in store.events(job_id) if e["type"] == "ROUTE_FALLTHROUGH"]
        assert fallthroughs == []
        # Only the two real attempts (one interrupted slow, one successful) recorded as attempts.
        attempts = store.fetchall("SELECT error_class FROM attempts WHERE job_id=? ORDER BY started_at", (job_id,))
        assert len(attempts) == 2
        assert attempts[-1]["error_class"] in (None, "ok")
        # The slow attempt must not be counted as a scored failure attempt.
        # It is recorded as slow_first_word but must not increment fallthrough counters.
        assert attempts[0]["error_class"] == "slow_first_word"
        # Route health must not mark slow_first_word as a scored failure class.
        health = store.fetchone("SELECT last_failure_class FROM route_health WHERE route_id=?", (route_a["id"],))
        assert health is not None
        assert health["last_failure_class"] != "slow_first_word"
    finally:
        store.close()


def test_the_next_model_is_not_blamed_for_the_waits_before_it(tmp_path, monkeypatch):
    """One session goes from model to model. The slow steps of the first one threw out each
    model after it within a second, until no free model was left."""
    monkeypatch.chdir(tmp_path)
    clock = Clock(start=10000.0)
    worktree = init_worktree(tmp_path / "wt")
    harness = FakeHarness(worktree=worktree)
    store = Store(tmp_path / "curator.db")
    try:
        routes = [route_row(name, free=1, privacy_class="hosted", access_type="api") for name in (MODEL_A, MODEL_B, MODEL_C)]
        for route in routes:
            _seed_route(store, route)

        def carried_over(entry, prompt, resume, state):
            harness.add_session("ses_old", worktree)
            state.session_id = "ses_old"
            harness.chat_history["ses_old"] = _slow_messages(clock.now - 1000, count=2)
            return _finishing(entry, prompt, resume, state, worktree=worktree, report_dir=_job_dir(tmp_path, job_id))

        launcher = scripted_launcher([carried_over])
        supervisor = _make_supervisor(store, harness, launcher, clock)
        job_id = _create_job(supervisor, worktree, tmp_path)
        assert supervisor.run(job_id, _selection(*routes))["status"] == "awaiting_review"
        assert len(launcher.calls) == 1
        assert not [e for e in store.events(job_id) if e["type"] == "SLOW_ROUTE"]
    finally:
        store.close()


def test_one_slow_step_does_not_rotate(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock(start=10000.0)
    worktree = init_worktree(tmp_path / "wt")
    harness = FakeHarness(worktree=worktree)
    store = Store(tmp_path / "curator.db")
    try:
        route_a = route_row(MODEL_A, free=1, privacy_class="hosted", access_type="api")
        route_b = route_row(MODEL_B, free=1, privacy_class="hosted", access_type="api")
        _seed_route(store, route_a)
        _seed_route(store, route_b)

        behaviors = []

        def one_slow_then_finish(entry, prompt, resume, state):
            harness.add_session("ses_one", worktree)
            # One slow step, one fast step.
            now = clock.now
            harness.chat_history["ses_one"] = [
                {"type": "user", "text": "go"},
                {"type": "assistant", "time": {"created": int((now - 200) * 1000), "firstToken": int((now - 50) * 1000)}},
                {"type": "user", "text": "next"},
                {"type": "assistant", "time": {"created": int((now - 40) * 1000), "firstToken": int((now - 39) * 1000)}},
            ]
            return _finishing(entry, prompt, resume, state, worktree=worktree, report_dir=_job_dir(tmp_path, job_id))

        behaviors.append(one_slow_then_finish)
        launcher = scripted_launcher(behaviors)
        supervisor = _make_supervisor(store, harness, launcher, clock)
        job_id = _create_job(supervisor, worktree, tmp_path)

        result = supervisor.run(job_id, _selection(route_a, route_b))

        assert result["status"] == "awaiting_review"
        assert len(launcher.calls) == 1
        assert launcher.calls[0]["entry"].native_id == MODEL_A
        assert not [e for e in store.events(job_id) if e["type"] == "SLOW_ROUTE"]
    finally:
        store.close()


def test_still_waiting_step_counts_as_slow(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock(start=10000.0)
    worktree = init_worktree(tmp_path / "wt")
    harness = FakeHarness(worktree=worktree)
    store = Store(tmp_path / "curator.db")
    try:
        route_a = route_row(MODEL_A, free=1, privacy_class="hosted", access_type="api")
        route_b = route_row(MODEL_B, free=1, privacy_class="hosted", access_type="api")
        _seed_route(store, route_a)
        _seed_route(store, route_b)

        behaviors = []

        def waiting_then_hang(entry, prompt, resume, state):
            harness.add_session("ses_wait", worktree)
            # Both steps still waiting (no firstToken): counts as slow.
            harness.chat_history["ses_wait"] = _slow_messages(clock.now, count=2, waiting_last=True)
            clock.now += 150.0
            # Make the first also waiting with no firstToken.
            harness.chat_history["ses_wait"][1] = {"type": "assistant", "time": {"created": int((clock.now - 140) * 1000)}}
            return FakeHandle(exit_after=None)

        def finish(entry, prompt, resume, state):
            return _finishing(entry, prompt, resume, state, worktree=worktree, report_dir=_job_dir(tmp_path, job_id))

        behaviors.extend([waiting_then_hang, finish])
        launcher = scripted_launcher(behaviors)
        supervisor = _make_supervisor(store, harness, launcher, clock)
        job_id = _create_job(supervisor, worktree, tmp_path)

        result = supervisor.run(job_id, _selection(route_a, route_b))

        assert result["status"] == "awaiting_review"
        slow_events = [e for e in store.events(job_id) if e["type"] == "SLOW_ROUTE"]
        assert len(slow_events) == 1
        # Waiting means no firstToken yet - the nudge must not fire for this queued wait.
        assert not [e for e in store.events(job_id) if e["type"] == "NO_PROGRESS"]
    finally:
        store.close()


def test_no_other_free_route_stays_put(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock(start=10000.0)
    worktree = init_worktree(tmp_path / "wt")
    harness = FakeHarness(worktree=worktree)
    store = Store(tmp_path / "curator.db")
    try:
        route_a = route_row(MODEL_A, free=1, privacy_class="hosted", access_type="api")
        _seed_route(store, route_a)

        behaviors = []

        def slow_then_finish(entry, prompt, resume, state):
            harness.add_session("ses_only", worktree)
            # Slow messages present, but no other route to rotate to.
            harness.chat_history["ses_only"] = _slow_messages(clock.now, count=2)
            return _finishing(entry, prompt, resume, state, worktree=worktree, report_dir=_job_dir(tmp_path, job_id))

        behaviors.append(slow_then_finish)
        launcher = scripted_launcher(behaviors)
        supervisor = _make_supervisor(store, harness, launcher, clock)
        job_id = _create_job(supervisor, worktree, tmp_path)

        result = supervisor.run(job_id, _selection(route_a))

        # With no other route, job must stay on this route and not be interrupted/rotated.
        assert result["status"] == "awaiting_review"
        assert len(launcher.calls) == 1
        assert not [e for e in store.events(job_id) if e["type"] == "SLOW_ROUTE"]
        # No cooldown applied when we can't rotate.
        row = store.fetchone("SELECT cooldown_until FROM route_health WHERE route_id=?", (route_a["id"],))
        assert row is None or not row["cooldown_until"]
        # No no-progress nudge while queued / staying put due to slow-first-word.
        assert not [e for e in store.events(job_id) if e["type"] == "NO_PROGRESS"]
    finally:
        store.close()


def test_named_route_is_exempt(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock(start=10000.0)
    worktree = init_worktree(tmp_path / "wt")
    harness = FakeHarness(worktree=worktree)
    store = Store(tmp_path / "curator.db")
    try:
        route_a = route_row(MODEL_A, free=1, privacy_class="hosted", access_type="api")
        route_b = route_row(MODEL_B, free=1, privacy_class="hosted", access_type="api")
        _seed_route(store, route_a)
        _seed_route(store, route_b)

        behaviors = []

        def slow_but_named(entry, prompt, resume, state):
            harness.add_session("ses_named", worktree)
            harness.chat_history["ses_named"] = _slow_messages(clock.now, count=2)
            return _finishing(entry, prompt, resume, state, worktree=worktree, report_dir=_job_dir(tmp_path, job_id))

        behaviors.append(slow_but_named)
        launcher = scripted_launcher(behaviors)
        supervisor = _make_supervisor(store, harness, launcher, clock)
        job_id = _create_job(supervisor, worktree, tmp_path)

        # The submitter named route_a explicitly.
        result = supervisor.run(job_id, _selection(route_a, route_b, requested_native_id=MODEL_A))

        assert result["status"] == "awaiting_review"
        assert len(launcher.calls) == 1
        assert launcher.calls[0]["entry"].native_id == MODEL_A
        assert not [e for e in store.events(job_id) if e["type"] == "SLOW_ROUTE"]
    finally:
        store.close()


def test_local_route_is_exempt(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock(start=10000.0)
    worktree = init_worktree(tmp_path / "wt")
    harness = FakeHarness(worktree=worktree)
    store = Store(tmp_path / "curator.db")
    try:
        # Two local routes: local must not be rotated for slow first word.
        route_local = route_row("local/slow-local", free=1, privacy_class="local", access_type="local", provider_id="local_proxy")
        route_local_b = route_row("local/other-local", free=1, privacy_class="local", access_type="local", provider_id="local_proxy")
        _seed_route(store, route_local)
        _seed_route(store, route_local_b)

        behaviors = []

        def slow_but_local(entry, prompt, resume, state):
            harness.add_session("ses_local", worktree)
            harness.chat_history["ses_local"] = _slow_messages(clock.now, count=2)
            return _finishing(entry, prompt, resume, state, worktree=worktree, report_dir=_job_dir(tmp_path, job_id))

        behaviors.append(slow_but_local)
        launcher = scripted_launcher(behaviors)
        supervisor = _make_supervisor(store, harness, launcher, clock)
        job_id = _create_job(supervisor, worktree, tmp_path)

        result = supervisor.run(job_id, _selection(route_local, route_local_b))

        assert result["status"] == "awaiting_review"
        assert len(launcher.calls) == 1
        assert launcher.calls[0]["entry"].native_id == "local/slow-local"
        assert not [e for e in store.events(job_id) if e["type"] == "SLOW_ROUTE"]
    finally:
        store.close()


def test_second_job_skips_cooled_route(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock(start=10000.0)
    worktree = init_worktree(tmp_path / "wt")
    harness = FakeHarness(worktree=worktree)
    store = Store(tmp_path / "curator.db")
    try:
        route_a = route_row(MODEL_A, free=1, privacy_class="hosted", access_type="api")
        route_b = route_row(MODEL_B, free=1, privacy_class="hosted", access_type="api")
        _seed_route(store, route_a)
        _seed_route(store, route_b)

        # First job: route A is slow, rotates to B and cools A.
        behaviors1 = []

        def slow_then_hang(entry, prompt, resume, state):
            harness.add_session("ses_job1", worktree)
            harness.chat_history["ses_job1"] = _slow_messages(clock.now, count=2)
            return FakeHandle(exit_after=None)

        def finish_b(entry, prompt, resume, state):
            return _finishing(entry, prompt, resume, state, worktree=worktree, report_dir=_job_dir(tmp_path, job1))

        behaviors1.extend([slow_then_hang, finish_b])
        launcher1 = scripted_launcher(behaviors1)
        supervisor1 = _make_supervisor(store, harness, launcher1, clock)
        job1 = _create_job(supervisor1, worktree, tmp_path)
        result1 = supervisor1.run(job1, _selection(route_a, route_b))
        assert result1["status"] == "awaiting_review"

        # Second job: route A is still cooling, so it should go to B directly.
        behaviors2 = []

        def finish_b2(entry, prompt, resume, state):
            return _finishing(entry, prompt, resume, state, worktree=worktree, report_dir=_job_dir(tmp_path, job2))

        behaviors2.append(finish_b2)
        launcher2 = scripted_launcher(behaviors2)
        supervisor2 = _make_supervisor(store, harness, launcher2, clock)
        job2 = _create_job(supervisor2, worktree, tmp_path)
        result2 = supervisor2.run(job2, _selection(route_a, route_b))

        assert result2["status"] == "awaiting_review"
        assert launcher2.calls[0]["entry"].native_id == MODEL_B
    finally:
        store.close()


def _steps(now: float, waits: list[float]) -> list[dict[str, Any]]:
    return [
        {"type": "assistant", "time": {"created": (now + 1 + i) * 1000, "firstToken": (now + 1 + i + wait) * 1000}}
        for i, wait in enumerate(waits)
    ]


def test_the_usual_wait_counts_only_this_models_steps() -> None:
    slow = _steps(1000.0, [60, 55, 70, 60, 58, 62])
    assert steady_first_word_s(slow, 2000.0) == 60
    # A few slow steps between quick ones are no reason to leave.
    assert steady_first_word_s(_steps(1000.0, [60, 3, 2, 70, 4, 2]), 2000.0) < 30
    # Too few steps to judge, also when the earlier ones were another model's.
    assert steady_first_word_s(slow[:5], 2000.0) == 0
    assert steady_first_word_s(slow, 2000.0, since=1003.0) == 0


def test_a_model_slow_at_every_step_hands_over_with_its_session(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clock = Clock(start=10000.0)
    worktree = init_worktree(tmp_path / "wt")
    harness = FakeHarness(worktree=worktree)
    store = Store(tmp_path / "curator.db")
    try:
        route_a = route_row(MODEL_A, free=1, privacy_class="hosted", access_type="api")
        route_b = route_row(MODEL_B, free=1, privacy_class="hosted", access_type="api")
        _seed_route(store, route_a)
        _seed_route(store, route_b)

        behaviors = []

        def slow_then_hang(entry, prompt, resume, state):
            harness.add_session("ses_slow", worktree)
            harness.chat_history["ses_slow"] = _steps(clock.now, [60, 55, 70, 60, 58, 62])
            return FakeHandle(exit_after=None)

        def finish(entry, prompt, resume, state):
            return _finishing(entry, prompt, resume, state, worktree=worktree, report_dir=_job_dir(tmp_path, job_id))

        behaviors.extend([slow_then_hang, finish])
        launcher = scripted_launcher(behaviors)
        supervisor = _make_supervisor(store, harness, launcher, clock)
        job_id = _create_job(supervisor, worktree, tmp_path)

        result = supervisor.run(job_id, _selection(route_a, route_b))

        assert result["status"] == "awaiting_review"
        # Rotated to the second route.
        assert launcher.calls[1]["entry"].native_id == MODEL_B
        # Same session carried over.
        assert launcher.calls[1]["state"].continue_session_id == "ses_slow"
        # SLOW_ROUTE event recorded with waits.
        slow_events = [e for e in store.events(job_id) if e["type"] == "SLOW_ROUTE"]
        assert len(slow_events) == 1
        data = slow_events[0]["payload"]
        assert data["native_id"] == MODEL_A
        assert data["session_id"] == "ses_slow"
        assert data["usual_wait_s"] == 60
        # Route A cooled in memory (plan entry) and in store.
        assert launcher.calls[0]["entry"].cooldown_until > clock.now
        row = store.fetchone("SELECT cooldown_until, last_failure_at, updated_at FROM route_health WHERE route_id=?", (route_a["id"],))
        assert row is not None and row["cooldown_until"]
        # Cooldown deadline is in the future; timestamps reflect real clock time (not the deadline).
        from curator.store import iso_to_epoch
        cooldown_until = iso_to_epoch(row["cooldown_until"])
        assert cooldown_until is not None and cooldown_until > clock.now
        assert row["last_failure_at"] is not None
        last_failure_at = iso_to_epoch(row["last_failure_at"])
        assert last_failure_at is not None
        assert abs(last_failure_at - clock.now) < 120
        assert abs(last_failure_at - cooldown_until) > 800
        # Slow rotation is not a scored failure: no fallthrough counters and no failed health class.
        fallthroughs = [e for e in store.events(job_id) if e["type"] == "ROUTE_FALLTHROUGH"]
        assert fallthroughs == []
        # Only the two real attempts (one interrupted slow, one successful) recorded as attempts.
        attempts = store.fetchall("SELECT error_class FROM attempts WHERE job_id=? ORDER BY started_at", (job_id,))
        assert len(attempts) == 2
        assert attempts[-1]["error_class"] in (None, "ok")
        # The slow attempt must not be counted as a scored failure attempt.
        # It is recorded as slow_first_word but must not increment fallthrough counters.
        assert attempts[0]["error_class"] == "slow_first_word"
        # Route health must not mark slow_first_word as a scored failure class.
        health = store.fetchone("SELECT last_failure_class FROM route_health WHERE route_id=?", (route_a["id"],))
        assert health is not None
        assert health["last_failure_class"] != "slow_first_word"
    finally:
        store.close()
