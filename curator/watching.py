"""Watching running jobs: find a stuck one and tell it what to change.

The supervisor's own watchdog restarts a job that stopped moving. This module
does the smaller, cheaper thing first: it reads the session of a job that shows
one of a handful of stall shapes, writes those facts down in a bounded block,
and lets the assigned orchestrator model name one cause and one action. A cause
has to quote a line that is in the facts, and a file it names has to exist:
a wrong answer is refused rather than acted on.

The whole thing works without a model. The signals are computed from the events
and the session; the model is asked only when a signal fires, at most once per
job every ten minutes and three times in a job. A hint that did not help is
shown to the model next time, so that it changes its mind instead of repeating
itself.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ._brief_utils import extract_numbered_points
from .harness import _tool_signature, _tool_started_ms, message_parts
from .store import Store, iso_to_epoch

log = logging.getLogger("curator.watching")

#: No commit and no passed test for this long: the job is doing something else.
QUIET_WORK_S = 600
#: The same test failing three times.
SAME_FAILURE_TIMES = 3
#: Reads without an edit in a row.
READS_IN_A_ROW = 15
#: The same command with the same result three times.
SAME_COMMAND_TIMES = 3
#: A first word over this long.
FIRST_WORD_LIMIT_S = 45.0
#: One hint per job in this window.
HINT_INTERVAL_S = 600.0
#: Hints in the whole job.
MAX_HINTS = 3
#: The facts, in characters. 12,000 tokens is about 36,000 characters of English
#: and code; this stays well inside it.
MAX_FACTS_CHARS = 36000
#: The same page state printed around the failing line.
TEST_LINES_AROUND = 12
#: The actions an answer may pick.
ACTIONS = ("tell_job", "other_model", "leave_alone")
#: Tool names that count as an edit (a real change, not just looking).
_EDIT_TOOLS = {"edit", "write", "patch", "multiedit", "apply_patch", "applypatch", "notebookedit", "create"}


# ---------------------------------------------------------------- the signals
@dataclass(frozen=True)
class Signal:
    """One reason to look at a job, named for the log and for the model."""

    kind: str
    detail: str

    def as_dict(self) -> dict[str, str]:
        return {"kind": self.kind, "detail": self.detail}


def _event_epoch(row: dict[str, Any]) -> float | None:
    return iso_to_epoch(str(row.get("created_at") or "")) or None


def _message_epoch(message: dict[str, Any]) -> float | None:
    """Best-effort epoch seconds for when a message was created/updated."""
    for source in (message, message.get("info") or {}):
        if not isinstance(source, dict):
            continue
        times = source.get("time") or {}
        for key in ("created", "start", "updated", "completed"):
            value = times.get(key)
            if value is None:
                continue
            try:
                ms = float(value)
            except (TypeError, ValueError):
                continue
            # OpenCode uses milliseconds.
            return ms / 1000.0 if ms > 1_000_000_000_000 else ms
    # Some harnesses put timestamps at top level.
    for key in ("created_at", "timestamp"):
        value = message.get(key)
        if isinstance(value, str):
            stamp = iso_to_epoch(value)
            if stamp:
                return stamp
    return None


def _looks_like_a_test_run(call: str) -> bool:
    return bool(re.search(r"\b(pytest|ruff|mypy|npm (run )?test|go test|cargo test|jest|vitest)\b", call))


def _looks_like_a_read(tool: str) -> bool:
    name = str(tool or "").lower()
    if name in {"read", "grep", "glob", "search", "fetch", "webfetch", "websearch", "list", "ls", "codesearch"}:
        return True
    return name.endswith("_search") or name.startswith("read") or name.startswith("list")


def _failing_result(part: dict[str, Any]) -> str | None:
    """The failing output of one tool part, or None when it did not fail."""
    state = part.get("state") or {}
    status = str(state.get("status") or "")
    output = str(state.get("output") or state.get("error") or "")
    if not output and isinstance(state.get("content"), list):
        output = "".join(str(item.get("text") or "") for item in state["content"] if isinstance(item, dict))
    if status == "error":
        return output
    lowered = output.lower()
    if status == "completed" and ("failed" in lowered or "error" in lowered or "traceback" in lowered):
        return output
    return None


def _passed_test_result(part: dict[str, Any]) -> bool:
    """True when this tool part looks like a test command that passed."""
    signature = _tool_signature(part)
    if signature is None:
        return False
    call = signature[0]
    if not _looks_like_a_test_run(call):
        return False
    state = part.get("state") or {}
    if str(state.get("status") or "") != "completed":
        return False
    output = str(state.get("output") or "")
    if not output and isinstance(state.get("content"), list):
        output = "".join(str(item.get("text") or "") for item in state["content"] if isinstance(item, dict))
    lowered = output.lower()
    if "failed" in lowered or "traceback" in lowered or "error" in lowered:
        return False
    return "passed" in lowered or "ok" in lowered


def _failure_key(output: str) -> str:
    """The part of a failure that names the same failure again (a line number may move)."""
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    for line in lines:
        if re.match(r"^(FAILED|E\s|AssertionError|Traceback|error)", line):
            return " ".join(line.split())[:200]
    return " ".join((lines[0] if lines else "").split())[:200]


def _attempt_started(events: list[dict[str, Any]]) -> float:
    """Start of the present attempt (latest), falling back to job start."""
    for row in reversed(events):
        if row.get("type") in ("ATTEMPT_STARTED", "JOB_STARTED"):
            stamp = _event_epoch(row)
            if stamp:
                return stamp
    for row in events:
        if row.get("type") == "JOB_STARTED":
            stamp = _event_epoch(row)
            if stamp:
                return stamp
    return 0.0


def signals_for(job: dict[str, Any], events: list[dict[str, Any]], messages: list[dict[str, Any]],
                *, now: float) -> list[Signal]:
    """Every stall shape this job shows, in a plain sentence.

    Nothing here needs a model: the events say when the last commit and test
    were, and the session shows what the worker did since.
    """
    found: list[Signal] = []
    job_id = str(job.get("id") or "")

    # 1. No commit and no passed test for ten minutes (this attempt).
    started = _attempt_started(events)
    moved = [stamp for row in events
             if row.get("type") == "COMMIT"
             if (stamp := _event_epoch(row)) and stamp >= started]
    passed_test_at: float | None = None
    for message in messages:
        for part in message_parts(message):
            if part.get("type") == "tool" and _passed_test_result(part):
                when = _tool_started_ms(part)
                when_s = (float(when) / 1000.0) if when is not None else None
                if when_s and (not started or when_s >= started):
                    passed_test_at = max(passed_test_at or 0.0, when_s)
    if passed_test_at:
        moved.append(passed_test_at)
    since = max(moved) if moved else started
    if since and now - since >= QUIET_WORK_S:
        found.append(Signal(
            "no_commit_or_test",
            f"no commit and no passed test for {int(now - since)} seconds (job {job_id})",
        ))

    # 2. The same test failing three times, and 4. the same command three times.
    failures: dict[str, int] = {}
    # Count by call alone, then compare result digests to decide sameness.
    commands: dict[str, dict[str, int]] = {}
    reads_in_a_row = 0
    worst_reads = 0
    first_word_at: float | None = None
    edits_since_failure: dict[str, int] = {}
    for message in messages:
        for part in message_parts(message):
            ptype = part.get("type")
            if ptype in ("text", "reasoning") and str(part.get("text") or part.get("reasoning") or "").strip():
                when = _tool_started_ms(part)
                when_s = (float(when) / 1000.0) if when is not None else None
                if when_s is None:
                    when_s = _message_epoch(message)
                if when_s and started and when_s < started:
                    pass
                elif first_word_at is None:
                    # Use timestamp when available, else treat as "now seen" (after start).
                    first_word_at = when_s if when_s else (started + 1.0 if started else now)
            if ptype != "tool":
                continue
            tool = str(part.get("tool") or part.get("name") or "")
            signature = _tool_signature(part)
            # Only count tool calls from this attempt when we know the attempt start.
            when = _tool_started_ms(part)
            when_s = (float(when) / 1000.0) if when is not None else None
            if started and when_s is not None and when_s < started:
                continue
            if signature is not None:
                call, digest = signature
                by_result = commands.setdefault(call, {})
                by_result[digest] = by_result.get(digest, 0) + 1
            if _looks_like_a_read(tool):
                reads_in_a_row += 1
                worst_reads = max(worst_reads, reads_in_a_row)
            elif tool.lower() in _EDIT_TOOLS:
                reads_in_a_row = 0
                # An edit means the next failure is a new attempt, not the same stuck one.
                for key in list(failures.keys()):
                    edits_since_failure[key] = edits_since_failure.get(key, 0) + 1
            output = _failing_result(part)
            if output and _looks_like_a_test_run(signature[0] if signature else tool):
                key = _failure_key(output)
                if key:
                    # Same failure only counts when there was no edit in between.
                    if edits_since_failure.get(key, 0) > 0:
                        failures[key] = 1
                        edits_since_failure[key] = 0
                    else:
                        failures[key] = failures.get(key, 0) + 1
    repeated_failure = max(failures.items(), key=lambda item: item[1], default=None)
    if repeated_failure and repeated_failure[1] >= SAME_FAILURE_TIMES:
        found.append(Signal(
            "same_test_failing",
            f"the same test failed {repeated_failure[1]} times: {repeated_failure[0][:160]}",
        ))
    repeated_command: tuple[str, int] | None = None
    for call, by_result in commands.items():
        same_result = max(by_result.values(), default=0)
        if same_result >= SAME_COMMAND_TIMES and (repeated_command is None or same_result > repeated_command[1]):
            repeated_command = (call, same_result)
    if repeated_command is not None:
        found.append(Signal(
            "same_command",
            f"the same command with the same result {repeated_command[1]} times: {repeated_command[0][:160]}",
        ))
    if worst_reads >= READS_IN_A_ROW:
        found.append(Signal(
            "reading_only",
            f"{worst_reads} reads or searches in a row without an edit",
        ))

    # 5. A first word over 45 seconds (this attempt).
    if started and first_word_at and first_word_at - started > FIRST_WORD_LIMIT_S:
        found.append(Signal(
            "slow_first_word",
            f"the first word came {int(first_word_at - started)} seconds after the job started",
        ))
    return found


# ------------------------------------------------------------------- the facts
@dataclass
class Facts:
    """What the orchestrator is shown: small enough to fit, and quotable."""

    text: str = ""
    lines: list[str] = field(default_factory=list)
    job_id: str = ""
    signal: Signal | None = None
    session_id: str = ""
    worktree: str = ""

    def has_line(self, quote: str) -> bool:
        """Is this exact line one of the facts (surrounding whitespace aside)?"""
        wanted = " ".join(str(quote or "").split())
        if len(wanted) < 12:
            return False
        return any(" ".join(line.split()) == wanted for line in self.lines)


def _brief_points(brief_path: str) -> list[str]:
    try:
        return [point for point in extract_numbered_points(brief_path) if point.strip()]
    except OSError:
        return []


def _page_names(page_text: str) -> list[str]:
    """The names a page file really has: data-testid values and headings."""
    names = re.findall(r"data-testid=[\"']([^\"']+)[\"']", page_text or "")
    names += re.findall(r"<h[1-6][^>]*>([^<]{1,80})</h[1-6]>", page_text or "")
    return list(dict.fromkeys(name.strip() for name in names if name.strip()))


def _test_around(test_file: Path, needle: str) -> str:
    """The lines of the test around the failing name, with its line numbers."""
    try:
        lines = test_file.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    at = 0
    for number, line in enumerate(lines):
        if needle and needle in line:
            at = number
            break
    first = max(0, at - TEST_LINES_AROUND)
    last = min(len(lines), at + TEST_LINES_AROUND + 1)
    return "\n".join(f"{number + 1}: {lines[number]}" for number in range(first, last))


def _error_context(worktree: str) -> tuple[str, str]:
    """The newest ``error-context.md`` in the folder, and its path."""
    try:
        found = sorted(Path(worktree).rglob("error-context.md"), key=lambda path: path.stat().st_mtime)
    except OSError:
        return "", ""
    return (found[-1].read_text(encoding="utf-8", errors="replace"), str(found[-1])) if found else ("", "")


def _last_ten_actions(messages: list[dict[str, Any]]) -> list[str]:
    actions: list[str] = []
    for message in messages:
        for part in message_parts(message):
            if part.get("type") != "tool":
                continue
            state = part.get("state") or {}
            tool = str(part.get("tool") or part.get("name") or "tool")
            raw = state.get("input") or {}
            said = " ".join(json.dumps(raw, sort_keys=True, default=str).split())[:200]
            actions.append(f"{tool} [{state.get('status') or '?'}] {said}")
    return actions[-10:]


def collect_facts(job: dict[str, Any], signal: Signal, messages: list[dict[str, Any]],
                  worktree: str, *, session_id: str = "", failing_test: str = "",
                  page_file: str = "") -> Facts:
    """The brief, the failure, the test around it, the page names, the last actions.

    The block is cut to ``MAX_FACTS_CHARS``; what is cut is said out loud, so a
    quote from the model can never be a line this function dropped.
    """
    facts = Facts(job_id=str(job.get("id") or ""), signal=signal, session_id=session_id, worktree=worktree)
    sections: list[tuple[str, str]] = []

    points = _brief_points(str(job.get("brief_path") or ""))
    if points:
        sections.append(("The task's open points", "\n".join(f"{index}. {point}" for index, point in
                                                              enumerate(points, start=1))))

    failure = ""
    for message in reversed(messages):
        for part in reversed(message_parts(message)):
            output = _failing_result(part) if part.get("type") == "tool" else None
            if output:
                failure = output
                break
        if failure:
            break
    if failure:
        sections.append(("The last failing test and its error", failure[-6000:]))

    page_state, page_path = _error_context(worktree)
    if page_state:
        sections.append((f"The page state ({page_path})", page_state[-4000:]))

    needle = failing_test or (page_file and Path(page_file).stem) or ""
    if failing_test:
        test_path = Path(worktree) / failing_test
        around = _test_around(test_path, needle)
        if around:
            sections.append((f"The lines of {failing_test} around the failure", around))

    if page_file:
        page_path_full = Path(worktree) / page_file
        try:
            names = _page_names(page_path_full.read_text(encoding="utf-8", errors="replace"))
        except OSError:
            names = []
        if names:
            sections.append((f"The names {page_file} really has", ", ".join(names)))

    actions = _last_ten_actions(messages)
    if actions:
        sections.append(("The last ten actions", "\n".join(actions)))

    lines = [f"The job {facts.job_id} shows: {signal.detail}"]
    for title, body in sections:
        lines.append(f"## {title}")
        lines.extend(body.splitlines())
    facts.lines = lines
    text = "\n".join(lines)
    if len(text) > MAX_FACTS_CHARS:
        text = text[:MAX_FACTS_CHARS] + f"\n[cut at {MAX_FACTS_CHARS} characters; {len(text) - MAX_FACTS_CHARS} left out]"
        facts.lines = [line for line in facts.lines if line in text]
    facts.text = text
    return facts


# ---------------------------------------------------------------- the answer
@dataclass(frozen=True)
class Verdict:
    action: str
    cause: str
    evidence: str
    hint: str = ""

    def as_dict(self) -> dict[str, str]:
        return {"action": self.action, "cause": self.cause, "evidence": self.evidence, "hint": self.hint}


@dataclass(frozen=True)
class Refused:
    reason: str

    def as_dict(self) -> dict[str, str]:
        return {"refused": self.reason}


def _mentioned_files(text: str) -> list[str]:
    """Paths an answer names, as written: a file it claims the folder has."""
    return re.findall(r"[\w./-]+\.(?:py|js|ts|tsx|jsx|html|css|json|md|yml|yaml|toml)", text or "")


def check_answer(raw: str, facts: Facts, worktree: str) -> Verdict | Refused:
    """The answer, or why it is refused: an invented quote, file or action.

    A quote has to be a whole line of the facts; a file has to exist in the
    folder; the action has to be one of the three; a hint has to be at most
    three points, each one line.
    """
    data = parse_json_object(raw)
    if data is None:
        return Refused("the answer was not JSON")
    action = str(data.get("action") or "").strip()
    if action not in ACTIONS:
        return Refused(f"the action {action!r} is not one of {', '.join(ACTIONS)}")
    evidence = str(data.get("evidence") or "").strip()
    if not facts.has_line(evidence):
        return Refused(f"the quoted line is not in the facts: {evidence[:120]!r}")
    cause = str(data.get("cause") or "").strip()
    if not cause:
        return Refused("no cause was given")
    for path in _mentioned_files(cause + " " + str(data.get("hint") or "")):
        if not (Path(worktree) / path).exists():
            return Refused(f"the file {path!r} does not exist in the folder")
    hint = ""
    if action == "tell_job":
        hint = _three_points(data.get("hint") or data.get("text") or "")
        if not hint:
            return Refused("tell_job without a point to tell")
    return Verdict(action=action, cause=cause[:500], evidence=evidence, hint=hint)


def _three_points(value: Any) -> str:
    """At most three points, each one line; a string or a list both work."""
    parts = value if isinstance(value, list) else str(value or "").splitlines()
    points = [" ".join(str(part).split()) for part in parts if str(part).strip()]
    return "\n".join(f"- {point[:300]}" for point in points[:3])


def parse_json_object(raw: str) -> dict[str, Any] | None:
    """The first JSON object in a model's answer, whatever it wrapped it in."""
    decoder = json.JSONDecoder()
    for at, char in enumerate(raw or ""):
        if char != "{":
            continue
        try:
            data, _end = decoder.raw_decode(raw[at:])
        except ValueError:
            continue
        if isinstance(data, dict):
            return data
    return None


def build_prompt(facts: Facts, working: str, earlier: Iterable[dict[str, Any]] = ()) -> str:
    """What the orchestrator is asked, with the hints that did not help yet."""
    said = list(earlier)[-MAX_HINTS:]
    tried = "\n".join(f"- {item.get('cause')}: {item.get('hint') or item.get('action')}" for item in said) or "nothing yet"
    return (
        "A running job is stuck. Name one cause and one action. Answer with JSON only, no prose:\n"
        '{"cause": "one sentence", "evidence": "a line quoted from the facts", "action": "tell_job",'
        ' "hint": ["at most 3 points"]}\n'
        'The action is one of tell_job, other_model, leave_alone. The evidence must be a line of the facts below,\n'
        "copied exactly. Name only files that exist in the folder.\n\n"
        f"## What was already tried\n{tried}\n\n## What the job is working on\n{working[:3000]}\n\n"
        f"## The facts\n{facts.text}\n"
    )


# ------------------------------------------------------------- the bookkeeping
def hints_so_far(store: Store, job_id: str) -> list[dict[str, Any]]:
    rows = store.fetchall(
        "SELECT payload_json, created_at FROM job_events WHERE job_id=? AND type='WATCH_HINT' ORDER BY sequence ASC",
        (job_id,),
    )
    out = []
    for row in rows:
        try:
            payload = json.loads(row.get("payload_json") or "{}")
        except (TypeError, ValueError):
            continue
        out.append({**payload, "at": row.get("created_at")})
    return out


def hints_for_job_page(store: Store, job_id: str) -> list[dict[str, Any]]:
    """Hints for the job page: cause and action, newest last."""
    out = []
    for item in hints_so_far(store, job_id):
        if item.get("kind") == "skipped":
            continue
        out.append({
            "at": item.get("at"),
            "cause": item.get("cause") or "",
            "action": item.get("action") or "",
            "evidence": item.get("evidence") or "",
            "hint": item.get("hint") or "",
            "signal": item.get("signal") or {},
            "refused": item.get("refused") or "",
        })
    return out


def may_hint(store: Store, job_id: str, now: float) -> tuple[bool, str]:
    """Whether another hint is allowed, and why not when it is not."""
    said = hints_so_far(store, job_id)
    if len(said) >= MAX_HINTS:
        return False, f"already {len(said)} hints for this job"
    last = iso_to_epoch(said[-1].get("at")) if said else None
    if last is not None and now - last < HINT_INTERVAL_S:
        return False, f"the last hint was {int(now - last)} seconds ago"
    return True, ""


def hint_id(job_id: str, index: int) -> str:
    return f"{job_id}:watch:{index}"


def tell_job(harness: Any, session_id: str, worktree: str, verdict: Verdict, *, message_id: str) -> bool:
    """Deliver the points into the running session; False when it could not be done."""
    send = getattr(harness, "send_synthetic_message", None)
    if not callable(send) or not session_id:
        return False
    text = ("The orchestrator watching this job says:\n" + verdict.hint +
            f"\nCause: {verdict.cause}\nChange that, then carry on.")
    try:
        send(session_id, cwd=worktree, text=text, message_id=message_id,
             description="Curator: why this job is stuck")
    except Exception as exc:  # a session that is gone is not a reason to fail the tick
        log.warning("watch hint for %s was not delivered: %s", session_id, exc)
        return False
    return True


# ----------------------------------------------------------- the orchestrator
def assigned_orchestrator(store: Store) -> dict[str, Any] | None:
    """The route that watches jobs: another job may provide ``curator.orchestrator``.

    Until then the roster gives the best usable model; a small local model is fine.
    """
    try:
        from . import orchestrator as _orch  # type: ignore[attr-defined]
        picked = getattr(_orch, "assigned", None)
        if callable(picked):
            got = picked(store)
            if isinstance(got, dict) and got.get("model"):
                return got
            if isinstance(got, str) and got:
                row = store.fetchone(
                    "SELECT id, native_id FROM routes WHERE id=? AND enabled=1 AND tombstoned=0", (got,)
                )
                if row:
                    return {"route_id": str(row["id"]), "model": str(row["native_id"]), "stand_in": False}
    except Exception:
        pass
    try:
        from .roster import create_roster
        roster = create_roster(store, None)
        card = roster.get_orchestrator_card()
        if card and card.route_id and card.model_id and card.model_id not in ("none", "not set"):
            return {"route_id": card.route_id, "model": card.model_id, "stand_in": False}
        for candidate in roster.get_all_cards().values():
            if candidate.is_usable() and candidate.route_id and candidate.model_id:
                return {"route_id": candidate.route_id, "model": candidate.model_id, "stand_in": True}
    except Exception:
        log.debug("no orchestrator route available", exc_info=True)
    return None


def ask_orchestrator(harness: Any, facts: Facts, working: str, earlier: list[dict[str, Any]],
                     *, model: str, cwd: str, timeout: float = 90.0) -> str:
    """Ask the orchestrator for one JSON answer; return its text or ''."""
    prompt = build_prompt(facts, working, earlier)
    probe = getattr(harness, "probe", None)
    if not callable(probe):
        return ""
    try:
        result = probe(model, prompt, cwd=cwd, timeout=timeout)
    except Exception as exc:
        log.warning("watch probe failed for %s: %s", model, exc)
        return ""
    return str(getattr(result, "stdout", "") or "")


def recent_messages_for_job(harness: Any, job: dict[str, Any], *, worktree: str, store: Store | None = None) -> tuple[str, list[dict[str, Any]]]:
    """The running session id and its recent messages, or ('', [])."""
    session_id = str(job.get("session_id") or "")
    if not session_id and store is not None:
        row = store.fetchone(
            "SELECT session_id FROM attempts WHERE job_id=? AND session_id IS NOT NULL AND session_id<>'' ORDER BY started_at DESC LIMIT 1",
            (str(job.get("id") or ""),),
        )
        session_id = str((row or {}).get("session_id") or "")
    if not session_id:
        # Last resort: the newest session the harness knows about in this folder.
        lister = getattr(harness, "sessions_in_worktree", None)
        if callable(lister):
            try:
                sessions = list(lister(worktree) or [])
                if sessions:
                    session_id = str((sessions[-1] or {}).get("id") or "")
            except Exception:
                session_id = ""
    if not session_id:
        return "", []
    reader = getattr(harness, "recent_messages", None)
    if not callable(reader):
        return session_id, []
    try:
        return session_id, list(reader(session_id, cwd=worktree, limit=80) or [])
    except Exception:
        return session_id, []


def _working_summary(brief_path: str, messages: list[dict[str, Any]]) -> str:
    points = _brief_points(brief_path)
    if points:
        return "\n".join(f"- {p}" for p in points[:8])
    for message in messages[:3]:
        for part in message_parts(message):
            if part.get("type") == "text" and str(part.get("text") or "").strip():
                return str(part["text"])[:1200]
    return ""


def watch_job(store: Store, harness: Any, job: dict[str, Any], *, now: float | None = None,
              model: str | None = None) -> dict[str, Any] | None:
    """Look at one running job; return the recorded action, or None when quiet.

    This is the housekeeping entry point. It never raises: a watching mistake
    must not break the supervisor loop.
    """
    now = float(now if now is not None else __import__("time").time())
    job_id = str(job.get("id") or "")
    worktree = str(job.get("worktree") or "")
    if not job_id or not worktree or not Path(worktree).is_dir():
        return None
    if str(job.get("state") or "") != "running":
        return None
    session_id, messages = recent_messages_for_job(harness, job, worktree=worktree, store=store)
    events = store.fetchall(
        "SELECT type, created_at, payload_json FROM job_events WHERE job_id=? ORDER BY sequence ASC",
        (job_id,),
    )
    found = signals_for(job, events, messages, now=now)
    if not found:
        return None
    signal = found[0]
    allowed, why_not = may_hint(store, job_id, now)
    at = __import__("datetime").datetime.fromtimestamp(now, __import__("datetime").timezone.utc).isoformat().replace("+00:00", "Z")
    record: dict[str, Any] = {
        "job_id": job_id,
        "signal": signal.as_dict(),
        "at": at,
    }
    if not allowed:
        # Not written down: this comes round every minute for every job that already had its hint.
        log.debug("job %s gets no hint now: %s", job_id, why_not)
        return None

    facts = collect_facts(job, signal, messages, worktree, session_id=session_id)
    earlier = hints_so_far(store, job_id)
    working = _working_summary(str(job.get("brief_path") or ""), messages)
    orch = assigned_orchestrator(store)
    route_id = str((orch or {}).get("route_id") or "")
    resolved_model = model or str((orch or {}).get("model") or "")
    model = resolved_model
    record["model"] = model
    record["route_id"] = route_id
    if not model:
        record["action"] = "leave_alone"
        record["cause"] = "no orchestrator model is available"
        record["evidence"] = signal.detail
        store.append_event(job_id, "WATCH_HINT", {"kind": "no_model", **record}, now=at)
        return record

    raw = ask_orchestrator(harness, facts, working, earlier, model=model, cwd=worktree)
    verdict = check_answer(raw, facts, worktree)
    if isinstance(verdict, Refused):
        record["action"] = "leave_alone"
        record["cause"] = verdict.reason
        record["evidence"] = signal.detail
        record["refused"] = verdict.reason
        store.append_event(job_id, "WATCH_HINT", {"kind": "refused", **record}, now=at)
        return record

    record.update(verdict.as_dict())
    delivered = False
    if verdict.action == "tell_job":
        index = len(earlier) + 1
        delivered = tell_job(harness, session_id, worktree, verdict, message_id=hint_id(job_id, index))
        record["delivered"] = delivered
    elif verdict.action == "other_model":
        store.execute(
            "UPDATE jobs SET needs_attention=1, attention_reason=? WHERE id=?",
            (f"orchestrator suggests another model: {verdict.cause[:300]}", job_id),
        )
        store.append_event(job_id, "JOB_NEEDS_ATTENTION", {"reason": "watch_other_model", "cause": verdict.cause})
    store.append_event(job_id, "WATCH_HINT", {"kind": "verdict", **record}, now=at)
    return record


def watch_running_jobs(store: Store, harness: Any, *, now: float | None = None, model: str | None = None) -> list[dict[str, Any]]:
    """Housekeeping pass: look at running jobs that show a stall shape."""
    rows = store.fetchall(
        "SELECT * FROM jobs WHERE state='running' ORDER BY updated_at ASC"
    )
    out: list[dict[str, Any]] = []
    for job in rows:
        try:
            record = watch_job(store, harness, job, now=now, model=model)
        except Exception as exc:  # never break housekeeping
            log.warning("watching job %s failed: %s", job.get("id"), exc)
            continue
        if record:
            # One question to a model per pass: the next job has its turn in the next one.
            out.append(record)
            break
    return out


__all__ = [
    "ACTIONS",
    "MAX_HINTS",
    "QUIET_WORK_S",
    "Facts",
    "Refused",
    "Signal",
    "Verdict",
    "ask_orchestrator",
    "assigned_orchestrator",
    "build_prompt",
    "check_answer",
    "collect_facts",
    "hint_id",
    "hints_for_job_page",
    "hints_so_far",
    "may_hint",
    "parse_json_object",
    "signals_for",
    "tell_job",
    "watch_job",
    "watch_running_jobs",
]

