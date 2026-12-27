"""Watching: detect a stuck job from facts and ask the orchestrator what to do.

The model is made up (FakeHarness.probe returns scripted JSON). The facts come
from real session shapes and real files in a temp worktree.
"""

from __future__ import annotations

import json
from pathlib import Path

from curator.harness import CommandResult
from curator.store import Store, utc_now_iso
from curator.watching import (
    MAX_HINTS,
    Facts,
    build_prompt,
    check_answer,
    collect_facts,
    hints_for_job_page,
    hints_so_far,
    may_hint,
    orchestrators,
    signals_for,
    watch_job,
)
from tests.curator_fakes import FakeHarness, seed_probe_ok, seed_route


def _store(tmp_path: Path) -> Store:
    return Store(tmp_path / "curator.db")


def _job(store: Store, tmp_path: Path, *, job_id: str = "job-1", brief: str = "1. Fix the page\n") -> dict:
    brief_path = tmp_path / "brief.md"
    brief_path.write_text(brief, encoding="utf-8")
    worktree = tmp_path / "work"
    worktree.mkdir(exist_ok=True)
    (worktree / "README.md").write_text("ok\n", encoding="utf-8")
    store.execute(
        "INSERT INTO jobs (id, state, worktree, brief_path, created_at, updated_at) VALUES (?,?,?,?,?,?)",
        (job_id, "running", str(worktree), str(brief_path), "2026-05-08T00:00:00Z", "2026-05-08T00:00:00Z"),
    )
    store.append_event(job_id, "JOB_STARTED", {"job_id": job_id}, now="2026-05-08T00:00:00Z")
    return dict(store.fetchone("SELECT * FROM jobs WHERE id=?", (job_id,)) or {})


def _tool(name: str, inp: dict, output: str = "", status: str = "completed") -> dict:
    return {"type": "tool", "tool": name, "state": {"status": status, "input": inp, "output": output}}


def _msg(*parts: dict) -> dict:
    return {"type": "assistant", "parts": list(parts)}


def test_reading_only_job_is_found(tmp_path: Path) -> None:
    """A finished job that goes on reading: many reads in a row, no edit."""
    store = _store(tmp_path)
    job = _job(store, tmp_path)
    messages = []
    for n in range(16):
        messages.append(_msg(_tool("read", {"filePath": f"web/file{n}.py"}, output=f"content {n}")))
    signals = signals_for(job, [], messages, now=1_800_000_000.0)
    kinds = [s.kind for s in signals]
    assert "reading_only" in kinds
    detail = next(s.detail for s in signals if s.kind == "reading_only")
    assert detail == "16 reads or searches in a row without an edit"


def test_same_test_failing_three_times_is_found(tmp_path: Path) -> None:
    """A test that waits for six views at once, failing the same way three times."""
    store = _store(tmp_path)
    job = _job(store, tmp_path)
    failure = (
        "FAILED tests/test_views.py::test_six_views - AssertionError: waited for 6 views at once\n"
        "E       AssertionError: expected 6 view panels, found 1\n"
    )
    messages = []
    for _ in range(3):
        messages.append(_msg(_tool("bash", {"command": "pytest -q tests/test_views.py"}, output=failure, status="completed")))
    signals = signals_for(job, [], messages, now=1_800_000_000.0)
    kinds = [s.kind for s in signals]
    assert "same_test_failing" in kinds
    detail = next(s.detail for s in signals if s.kind == "same_test_failing")
    assert "3 times" in detail
    assert "waited for 6 views at once" in detail or "FAILED tests/test_views.py" in detail


def test_same_command_three_times_is_found(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job = _job(store, tmp_path)
    messages = []
    for _ in range(3):
        messages.append(_msg(_tool("bash", {"command": "npm run build"}, output="error: missing import\n", status="error")))
    signals = signals_for(job, [], messages, now=1_800_000_000.0)
    assert any(s.kind == "same_command" for s in signals)


def test_same_failure_after_edit_is_not_counted_as_same(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job = _job(store, tmp_path)
    failure = "FAILED tests/test_views.py::test_six_views - AssertionError: waited for 6 views at once\n"
    messages = [
        _msg(_tool("bash", {"command": "pytest -q tests/test_views.py"}, output=failure, status="completed")),
        _msg(_tool("bash", {"command": "pytest -q tests/test_views.py"}, output=failure, status="completed")),
        _msg(_tool("edit", {"filePath": "web/app.py"}, output="ok")),
        _msg(_tool("bash", {"command": "pytest -q tests/test_views.py"}, output=failure, status="completed")),
    ]
    signals = signals_for(job, [], messages, now=1_800_000_000.0)
    assert not any(s.kind == "same_test_failing" for s in signals)


def test_same_command_different_result_is_not_counted(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job = _job(store, tmp_path)
    messages = [
        _msg(_tool("bash", {"command": "npm run build"}, output="error: missing import\n", status="error")),
        _msg(_tool("bash", {"command": "npm run build"}, output="error: other thing\n", status="error")),
        _msg(_tool("bash", {"command": "npm run build"}, output="error: third thing\n", status="error")),
    ]
    signals = signals_for(job, [], messages, now=1_800_000_000.0)
    assert not any(s.kind == "same_command" for s in signals)


def test_no_commit_or_test_for_ten_minutes(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job = _job(store, tmp_path)
    # JOB_STARTED was at 2026-05-08T00:00:00Z (epoch 1778198400)
    signals = signals_for(job, store.fetchall("SELECT type, created_at FROM job_events WHERE job_id='job-1' ORDER BY sequence ASC"), [], now=1778198400.0 + 601)
    assert any(s.kind == "no_commit_or_test" for s in signals)


def test_no_commit_signal_uses_present_attempt_not_old_start(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job = _job(store, tmp_path)
    # Old job start long ago, but a new attempt started just now.
    store.append_event("job-1", "ATTEMPT_STARTED", {"attempt": 2}, now="2026-05-08T03:00:00Z")
    events = store.fetchall("SELECT type, created_at FROM job_events WHERE job_id='job-1' ORDER BY sequence ASC")
    # Only 5 minutes since the new attempt: should NOT fire.
    now = 1778209200.0 + 300  # 2026-05-08T03:05:00Z
    signals = signals_for(job, events, [], now=now)
    assert not any(s.kind == "no_commit_or_test" for s in signals)
    # 11 minutes since new attempt: should fire.
    signals = signals_for(job, events, [], now=1778209200.0 + 661)
    assert any(s.kind == "no_commit_or_test" for s in signals)


def test_first_word_over_45_seconds(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job = _job(store, tmp_path)
    # A first text part arriving 60s after start (started at 1778198400). _tool_started_ms reads time.start.
    msg = {"type": "assistant", "parts": [{"type": "text", "text": "hello", "time": {"created": (1778198400.0 + 60) * 1000}}]}
    signals = signals_for(job, store.fetchall("SELECT type, created_at FROM job_events WHERE job_id='job-1' ORDER BY sequence ASC"), [msg], now=1778198400.0 + 120)
    assert any(s.kind == "slow_first_word" for s in signals)


def test_collects_facts_with_page_names_and_test_lines(tmp_path: Path) -> None:
    """A test that waits for a name the page does not have: facts show real names."""
    store = _store(tmp_path)
    job = _job(store, tmp_path, brief="1. Make the status card show the run name\n2. Keep the old layout\n")
    worktree = Path(job["worktree"])
    (worktree / "web").mkdir()
    (worktree / "web" / "page.html").write_text(
        '<h1>Run board</h1>\n<div data-testid="status-card">ok</div>\n<div data-testid="run-list">list</div>\n',
        encoding="utf-8",
    )
    (worktree / "tests").mkdir()
    (worktree / "tests" / "test_page.py").write_text(
        "def test_status():\n    page.get_by_test_id('run-name').wait_for()\n    assert True\n",
        encoding="utf-8",
    )
    (worktree / "test-results").mkdir()
    (worktree / "test-results" / "error-context.md").write_text(
        "# Page snapshot\n- heading 'Run board'\n- text 'ok'\n", encoding="utf-8",
    )
    failure = "FAILED tests/test_page.py::test_status - TimeoutError: waiting for get_by_test_id('run-name')\n"
    messages = [_msg(_tool("bash", {"command": "pytest -q tests/test_page.py"}, output=failure, status="completed"))]
    signal = signals_for(job, [], messages, now=1_800_000_000.0)[0] if signals_for(job, [], messages, now=1_800_000_000.0) else None
    # Force a signal for fact collection.
    from curator.watching import Signal
    sig = signal or Signal("same_test_failing", "the same test failed 3 times: waiting for run-name")
    facts = collect_facts(job, sig, messages, str(worktree), failing_test="tests/test_page.py", page_file="web/page.html")
    assert "Make the status card show the run name" in facts.text
    assert "The page state" in facts.text
    assert "run-name" in facts.text  # from test/error
    assert "status-card" in facts.text  # real name the page has
    assert "run-list" in facts.text
    assert "Run board" in facts.text
    assert "The last ten actions" in facts.text
    assert "pytest -q tests/test_page.py" in facts.text


def test_refuses_invented_file_name(tmp_path: Path) -> None:
    """An invented file name is refused, not acted on."""
    store = _store(tmp_path)
    job = _job(store, tmp_path)
    worktree = Path(job["worktree"])
    from curator.watching import Facts, Signal
    facts = Facts(
        text="The job job-1 shows: reading only\n## The last ten actions\nread [completed] {\"filePath\": \"web/app.py\"}\n",
        lines=[
            "The job job-1 shows: reading only",
            "## The last ten actions",
            'read [completed] {"filePath": "web/app.py"}',
        ],
        job_id="job-1",
        signal=Signal("reading_only", "16 reads in a row"),
        worktree=str(worktree),
    )
    raw = json.dumps({
        "cause": "it keeps reading instead of editing web/ghost_file.py",
        "evidence": 'read [completed] {"filePath": "web/app.py"}',
        "action": "tell_job",
        "hint": ["open web/ghost_file.py and edit it"],
    })
    verdict = check_answer(raw, facts, str(worktree))
    assert getattr(verdict, "reason", None)
    assert "ghost_file.py" in verdict.reason
    assert "does not exist" in verdict.reason


def test_refuses_quote_not_in_facts(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job = _job(store, tmp_path)
    worktree = Path(job["worktree"])
    from curator.watching import Facts, Signal
    facts = Facts(
        text="line one\nline two is here for evidence\n",
        lines=["line one", "line two is here for evidence"],
        job_id="job-1",
        signal=Signal("reading_only", "16 reads"),
        worktree=str(worktree),
    )
    raw = json.dumps({
        "cause": "something",
        "evidence": "this line was never in the facts at all",
        "action": "leave_alone",
    })
    verdict = check_answer(raw, facts, str(worktree))
    assert "not in the facts" in verdict.reason


def test_watch_job_tells_running_session_and_records_hint(tmp_path: Path) -> None:
    """A made-up model returns tell_job; the hint goes into the session and is recorded."""
    store = _store(tmp_path)
    job = _job(store, tmp_path, brief="1. Fix the status card\n")
    worktree = Path(job["worktree"])
    (worktree / "web").mkdir()
    (worktree / "web" / "page.html").write_text('<div data-testid="status-card">ok</div>\n', encoding="utf-8")

    harness = FakeHarness(worktree=str(worktree))
    harness.add_session("ses-1", directory=str(worktree), updated_epoch=1778198400.0)
    # 16 reads in a row, no edit.
    harness.chat_history["ses-1"] = [
        _msg(_tool("read", {"filePath": f"web/file{n}.py"}, output=f"content {n}"))
        for n in range(16)
    ]
    # The model's answer quotes a real fact line and gives 3 points.
    # We need to know a fact line; the watcher builds facts. Use the action line shape.
    evidence = 'read [completed] {"filePath": "web/file15.py"}'
    harness.probe_responses = [CommandResult(
        ["probe"], 0,
        json.dumps({
            "cause": "the worker keeps reading and never edits",
            "evidence": evidence,
            "action": "tell_job",
            "hint": ["Open web/page.html and make the needed edit.", "Run the test once.", "Commit the fix."],
        }),
        "",
    )]

    record = watch_job(store, harness, job, now=1778198400.0 + 700, model="made-up-model")
    assert record is not None
    assert record["action"] == "tell_job"
    assert record["delivered"] is True
    assert harness.synthetic
    assert "Open web/page.html" in harness.synthetic[0]["text"]
    assert "Cause:" in harness.synthetic[0]["text"]

    # Hint is stored and shown on the job page.
    hints = hints_for_job_page(store, "job-1")
    assert len(hints) == 1
    assert hints[0]["cause"] == "the worker keeps reading and never edits"
    assert hints[0]["action"] == "tell_job"
    assert "status-card" not in hints[0]["cause"]  # cause is what model said


def test_hint_limit_and_interval(tmp_path: Path) -> None:
    store = _store(tmp_path)
    _job(store, tmp_path)
    now = 1_800_000_000.0
    for n in range(MAX_HINTS):
        store.append_event("job-1", "WATCH_HINT", {"kind": "verdict", "cause": f"c{n}", "action": "tell_job", "hint": "h"}, now=f"2026-05-08T00:0{n}:00Z")
    ok, why = may_hint(store, "job-1", now)
    assert ok is False
    assert "already 3 hints" in why


def test_hint_not_repeated_within_ten_minutes(tmp_path: Path) -> None:
    store = _store(tmp_path)
    _job(store, tmp_path)
    store.append_event("job-1", "WATCH_HINT", {"kind": "verdict", "cause": "c", "action": "tell_job"}, now="2026-05-08T00:00:00Z")
    ok, why = may_hint(store, "job-1", 1778198400.0 + 300)
    assert ok is False
    assert "seconds ago" in why
    ok2, _ = may_hint(store, "job-1", 1778198400.0 + 601)
    assert ok2 is True


def test_previous_hint_is_shown_to_model(tmp_path: Path) -> None:
    store = _store(tmp_path)
    _job(store, tmp_path)
    store.append_event("job-1", "WATCH_HINT", {"kind": "verdict", "cause": "old cause", "action": "tell_job", "hint": "- do X"}, now="2026-05-08T00:00:00Z")
    from curator.watching import Facts, Signal
    facts = Facts(text="line one\nline two is evidence here\n", lines=["line one", "line two is evidence here"], job_id="job-1", signal=Signal("reading_only", "reads"), worktree=str(tmp_path))
    prompt = build_prompt(facts, "working on it", earlier=hints_so_far(store, "job-1"))
    assert "old cause" in prompt
    assert "do X" in prompt
    assert "What was already tried" in prompt


def test_real_loop_hints_once_and_refuses_wrong_quote(tmp_path: Path) -> None:
    """Through the real housekeeping entry: stuck job gets one hint; bad quote is refused."""
    store = _store(tmp_path)
    job = _job(store, tmp_path, brief="1. Fix the status card\n")
    worktree = Path(job["worktree"])
    (worktree / "web").mkdir()
    (worktree / "web" / "page.html").write_text('<div data-testid="status-card">ok</div>\n', encoding="utf-8")

    harness = FakeHarness(worktree=str(worktree))
    harness.add_session("ses-1", directory=str(worktree), updated_epoch=1778198400.0)
    harness.chat_history["ses-1"] = [
        _msg(_tool("read", {"filePath": f"web/file{n}.py"}, output=f"content {n}"))
        for n in range(16)
    ]
    # First answer: wrong quote -> refused, no message delivered.
    harness.probe_responses = [CommandResult(
        ["probe"], 0,
        json.dumps({
            "cause": "keeps reading",
            "evidence": "this line is not in the facts at all",
            "action": "tell_job",
            "hint": ["edit the file"],
        }),
        "",
    )]
    from curator.watching import watch_running_jobs
    records = watch_running_jobs(store, harness, now=1778198400.0 + 700, model="made-up-model")
    assert len(records) == 1
    assert records[0]["action"] == "leave_alone"
    assert "not in the facts" in records[0]["cause"]
    assert harness.synthetic == []

    # Second pass after interval: correct quote -> hint delivered exactly once.
    evidence = 'read [completed] {"filePath": "web/file15.py"}'
    harness.probe_responses = [CommandResult(
        ["probe"], 0,
        json.dumps({
            "cause": "the worker keeps reading and never edits",
            "evidence": evidence,
            "action": "tell_job",
            "hint": ["Open web/page.html and make the needed edit.", "Run the test once.", "Commit the fix."],
        }),
        "",
    )]
    records = watch_running_jobs(store, harness, now=1778198400.0 + 700 + 601, model="made-up-model")
    assert len(records) == 1
    assert records[0]["action"] == "tell_job"
    assert len(harness.synthetic) == 1
    assert "Open web/page.html" in harness.synthetic[0]["text"]

    # Third pass: limit/interval means no second delivery.
    records = watch_running_jobs(store, harness, now=1778198400.0 + 700 + 602, model="made-up-model")
    assert records == []
    assert len(harness.synthetic) == 1
    # Looking again does not start the pause anew: written down are only the two answers.
    assert len(hints_so_far(store, "job-1")) == 2


def test_one_model_is_asked_per_pass(tmp_path: Path, monkeypatch) -> None:
    import curator.watching as watching

    store = _store(tmp_path)
    monkeypatch.setattr(store, "fetchall", lambda *a, **k: [{"id": "a"}, {"id": "b"}, {"id": "c"}])
    asked: list[str] = []

    def look(_store, _harness, job, **_kwargs):
        asked.append(job["id"])
        return None if job["id"] == "a" else {"job_id": job["id"]}

    monkeypatch.setattr(watching, "watch_job", look)
    assert watching.watch_running_jobs(store, None) == [{"job_id": "b"}]
    assert asked == ["a", "b"]


def test_the_model_for_stuck_jobs_is_free_works_now_and_has_a_name_opencode_knows(tmp_path: Path) -> None:
    store = _store(tmp_path)
    assert orchestrators(store) == []
    seed_route(store, "local", native_id="alpaca-local/small", free=1, privacy_class="local")
    seed_route(store, "paid", native_id="openrouter/dear", free=0, privacy_class="hosted")
    seed_route(store, "a-untried", native_id="openrouter/untried:free", free=1, privacy_class="hosted")
    seed_route(store, "online", native_id="openrouter/good:free", free=1, privacy_class="hosted")
    for route in ("local", "paid", "online"):
        seed_probe_ok(store, route)
    _job(store, tmp_path)
    seed_route(store, "worker", native_id="openrouter/worker:free", free=1, privacy_class="hosted")
    store.execute("INSERT INTO attempts (id, job_id, route_id, attempt_number, started_at, ended_at, error_class)"
                  " VALUES ('a', 'job-1', 'worker', 1, ?, ?, 'ok')", (utc_now_iso(), utc_now_iso()))
    names = [one["model"] for one in orchestrators(store)]
    assert names == ["openrouter/worker:free", "openrouter/good:free", "alpaca-local/small"]
    assert [one["route_id"] for one in orchestrators(store, private=True)] == ["local"]


def test_a_stuck_job_is_asked_about_without_a_model_being_named(tmp_path: Path) -> None:
    """Every call for help ended in "no model" on Dec 26, 2026: the lookup itself was broken."""
    store = _store(tmp_path)
    job = _job(store, tmp_path)
    harness = FakeHarness(worktree=job["worktree"])
    harness.add_session("ses-1", directory=job["worktree"], updated_epoch=1778198400.0)
    harness.chat_history["ses-1"] = [_msg(_tool("read", {"filePath": f"file{n}.py"}, output=f"{n}")) for n in range(16)]
    for n in range(MAX_HINTS):
        store.append_event("job-1", "WATCH_HINT", {"kind": "no_model"}, now=f"2026-05-08T00:0{n}:00Z")
    seed_route(store, "local", native_id="alpaca-local/small", free=1, privacy_class="local")
    seed_probe_ok(store, "local")
    record = watch_job(store, harness, job, now=1778198400.0 + 90000)
    assert record is not None
    assert record["model"] == "alpaca-local/small"


def test_the_next_model_is_asked_when_the_first_says_nothing(tmp_path: Path) -> None:
    store = _store(tmp_path)
    job = {**_job(store, tmp_path), "privacy": "dev"}
    harness = FakeHarness(worktree=job["worktree"])
    harness.add_session("ses-1", directory=job["worktree"], updated_epoch=1778198400.0)
    harness.chat_history["ses-1"] = [_msg(_tool("read", {"filePath": f"file{n}.py"}, output=f"{n}")) for n in range(16)]
    for name in ("one", "two", "three"):
        seed_route(store, name, native_id=f"openrouter/{name}:free", free=1, privacy_class="hosted")
        seed_probe_ok(store, name)
    asked = []

    def probe(model, prompt, *, cwd, timeout):
        asked.append(model)
        return CommandResult(["probe"], 0, "" if len(asked) == 1 else "words, no JSON", "")

    harness.probe = probe
    record = watch_job(store, harness, job, now=1778198400.0 + 700)
    assert len(asked) == 2 and record["model"] == asked[1]
    assert record["refused"] == "the answer was not JSON"

    harness.probe = lambda *args, **kwargs: CommandResult(["probe"], 1, "", "")
    record = watch_job(store, harness, job, now=1778198400.0 + 1400)
    assert record["cause"] == "no model answered"
    assert may_hint(store, "job-1", 1778198400.0 + 90000) == (True, "")


def test_a_part_of_a_line_is_a_quote_and_invented_words_are_not() -> None:
    """The first live answer quoted what Curator itself had said, without the words before it, and was refused."""
    facts = Facts(lines=["The job job-1 shows: no commit and no passed test for 603 seconds", "short"])
    assert facts.has_line("no commit and no passed test for 603 seconds")
    assert facts.has_line("The job job-1 shows: no commit and  no passed test for 603 seconds")
    assert not facts.has_line("no commit and no passed test for 900 seconds")
    assert not facts.has_line("no commit and no passed test for 603 seconds short")
    assert not facts.has_line("short")


def test_watch_probe_runs_outside_the_job_worktree_and_other_model_does_not_crash(tmp_path: Path) -> None:
    """Watcher probes must never run with cwd=worktree (that creates an unowned session that fails verify_no_writer),
    and an other_model verdict must record JOB_NEEDS_ATTENTION without referencing missing columns.
    """
    store = _store(tmp_path)
    job = _job(store, tmp_path)
    harness = FakeHarness(worktree=job["worktree"])
    harness.add_session("ses-1", directory=job["worktree"], updated_epoch=1778198400.0)
    harness.chat_history["ses-1"] = [_msg(_tool("read", {"filePath": f"web/file{n}.py"}, output=f"{n}")) for n in range(16)]
    probe_cwds: list[str] = []

    def fake_probe(model: str, prompt: str, *, cwd: str, timeout: float = 45.0):
        probe_cwds.append(cwd)
        return CommandResult(
            ["probe"], 0,
            json.dumps({
                "cause": "the model only reads files and never edits",
                "evidence": 'read [completed] {"filePath": "web/file15.py"}',
                "action": "other_model",
                "hint": [],
            }),
            "",
        )

    harness.probe = fake_probe
    record = watch_job(store, harness, job, now=1778198400.0 + 700, model="made-up-model")
    assert record is not None
    assert record["action"] == "other_model"
    assert len(probe_cwds) == 1
    assert Path(probe_cwds[0]).resolve() != Path(job["worktree"]).resolve()
    events = store.fetchall("SELECT type FROM job_events WHERE job_id=? ORDER BY sequence", ("job-1",))
    types = [e["type"] for e in events]
    assert "JOB_NEEDS_ATTENTION" in types
    assert "WATCH_HINT" in types


def test_mentioned_files_preserves_tsx_and_accepts_existing_basename(tmp_path: Path) -> None:
    """Header.tsx must not be truncated to Header.ts, and a bare filename that exists in a subfolder is valid."""
    worktree = tmp_path / "work"
    comp = worktree / "services" / "ui" / "src" / "components"
    comp.mkdir(parents=True)
    (comp / "Header.tsx").write_text("export const Header = () => null;\n", encoding="utf-8")
    facts = Facts(lines=["no commit and no passed test for 610 seconds"])
    raw = json.dumps({
        "cause": "Stuck editing Header.tsx without running tests",
        "evidence": "no commit and no passed test for 610 seconds",
        "action": "tell_job",
        "hint": ["Run the Header.tsx test once and commit."],
    })
    verdict = check_answer(raw, facts, str(worktree))
    assert not hasattr(verdict, "reason"), f"unexpected refusal: {verdict}"
    assert verdict.action == "tell_job"

    bad = json.dumps({
        "cause": "Stuck editing MissingWidget.tsx",
        "evidence": "no commit and no passed test for 610 seconds",
        "action": "tell_job",
        "hint": ["Open MissingWidget.tsx."],
    })
    refused = check_answer(bad, facts, str(worktree))
    assert getattr(refused, "reason", "") == "the file 'MissingWidget.tsx' does not exist in the folder"
