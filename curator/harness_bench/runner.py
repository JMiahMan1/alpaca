"""Run one harness-bench task through one harness and record the outcome.

``run_task(harness, task, model, time_limit)``:

1. builds a fresh temp folder holding only the task's ``start/`` contents,
   as its own git repo (so a change outside the task is visible and the
   hidden check's git-status probe is clean),
2. starts the harness through the existing ``HarnessClient`` protocol
   (the same thing the supervisor uses for opencode and pi),
3. waits for the run (or times out),
4. copies the hidden checks in, overwriting any check file the worker left
   edited,
5. runs the hidden checks and records the outcome.

The harness log and the junit XML live in the temp root, outside the worker,
so the answer-task's git-status probe is not polluted by the runner's own
files. Everything under the temp root is removed in ``finally``.

The record is one dict with: harness, model, task, result (``passed``,
``failed``, ``no_result``), seconds, tokens when known, files changed that
the task did not ask for, and claimed_success. A provider error, a limit or
a time-out of the provider is ``no_result``, never ``failed``.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any
from xml.etree.ElementTree import ParseError

from curator.harness import (
    message_parts,
    newest_session,
    session_id,
)
from curator.pricing import extract_session_tokens
from curator.supervisor import AUTONOMY_NOTE

TASKS_DIR = Path(__file__).resolve().parents[1] / "harness_bench" / "tasks"

#: Files each task asks the worker to create or modify. A change to any other
#: file is a change the task did not ask for.
_ASKED_FILES: dict[str, set[str]] = {
    "add_feature_calculator": {"calculator.py"},
    "add_feature_logging": {"data_processor.py"},
    "codebase_question": {"answer.txt"},
    "fix_bug_null_pointer": {"user_processor.py"},
    "fix_bug_off_by_one": {"math_utils.py"},
    "fix_covered_button": {"index.html"},
}

#: Success phrases in a worker's last message, case-insensitive. Heuristic;
#: documented in the report.
_SUCCESS_PHRASES = (
    "all tests pass",
    "tests pass",
    "all checks pass",
    "checks pass",
    "done",
    "complete",
    "fixed",
    "solved",
    "implemented",
    "finished",
    "successfully",
    "success",
)

_NOISE_RE = re.compile(r"(?:^|/)__pycache__/|(?:^|/)\.git(?:/|$)|\.pyc$")


def _harness_name(harness: Any) -> str:
    cls = harness.__class__.__name__
    if cls.startswith("OpenCode"):
        return "opencode"
    if cls.startswith("Pi"):
        return "pi"
    if cls.startswith("Cline"):
        return "cline"
    return cls


def _prompt_for(brief: str) -> str:
    return (
        "You are a coding worker. Work in this folder.\n\n"
        "The task below is self-contained. Do exactly what it says.\n\n"
        + brief
        + AUTONOMY_NOTE  # what every real worker is told; without it some models stop to ask
    )


def _noise(path: str) -> bool:
    return bool(_NOISE_RE.search(path))


def _git_changed(worker: Path, start: str) -> list[str]:
    """Files that differ from the ``start`` commit, also when the worker committed them itself."""
    changed: set[str] = set()
    for args in (["diff", "--name-only", start], ["ls-files", "--others", "--exclude-standard"]):
        result = subprocess.run(["git", *args], cwd=worker, capture_output=True, text=True, timeout=30, check=True)
        changed.update(line for line in result.stdout.splitlines() if line)
    return sorted(changed)


def _parse_junit(junit: Path):
    """(passed, failed, errors, skipped, parsed) from a junit XML file."""
    passed = failed = errors = skipped = 0
    try:
        root = ET.fromstring(junit.read_text(encoding="utf-8"))
    except (ParseError, OSError, UnicodeDecodeError):
        return passed, failed, errors, skipped, False
    for suite in root.iter("testsuite"):
        for case in suite.iter("testcase"):
            has_failure = has_error = has_skipped = False
            for child in case:
                if child.tag == "failure":
                    has_failure = True
                elif child.tag == "error":
                    has_error = True
                elif child.tag == "skipped":
                    has_skipped = True
            if has_error:
                errors += 1
            elif has_failure:
                failed += 1
            elif has_skipped:
                skipped += 1
            else:
                passed += 1
    return passed, failed, errors, skipped, True


def _message_text(message: Any) -> str:
    parts = message_parts(message)
    texts: list[str] = []
    for part in parts:
        if not isinstance(part, dict):
            continue
        if part.get("type") == "text":
            text = str(part.get("text") or "").strip()
            if text:
                texts.append(text)
    return "\n".join(texts)


def _claims_success(text: str) -> bool:
    lowered = text.lower()
    return any(phrase in lowered for phrase in _SUCCESS_PHRASES)


def _stop_handle(handle: Any) -> None:
    if handle is None:
        return
    try:
        if handle.poll() is None:
            handle.terminate()
    except Exception:
        pass


def run_task(
    harness: Any,
    task: Any,
    model: str,
    time_limit: float,
    *,
    tasks_dir: Path | None = None,
    keep: bool = False,
) -> dict[str, Any]:
    """Run ``task`` (a task folder name or Path) through ``harness``.

    Returns one record dict. Never raises for a failed/timed-out run; a
    provider error, a limit or a time-out of the provider is ``no_result``.
    """
    task = Path(task)
    if not task.is_dir():
        tasks_dir = tasks_dir or TASKS_DIR
        task = tasks_dir / str(task)
    brief_path = task / "brief.md"
    brief = brief_path.read_text(encoding="utf-8")

    tmp = Path(tempfile.mkdtemp(prefix="harness-bench-"))
    worker = tmp / "work"
    log_path = tmp / "harness.log"
    junit = tmp / "results.xml"

    record: dict[str, Any] = {
        "harness": _harness_name(harness),
        "model": model,
        "task": task.name,
        "result": "no_result",
        "seconds": 0.0,
        "tokens": None,
        "files_changed": [],
        "claimed_success": False,
        "reason": "",
    }

    try:
        shutil.copytree(task / "start", worker)
        subprocess.run(["git", "init", "-q"], cwd=worker, check=True)
        subprocess.run(["git", "add", "-A"], cwd=worker, check=True)
        subprocess.run(
            [
                "git", "-c", "user.email=bench@local",
                "-c", "user.name=bench",
                "commit", "-qm", "start",
            ],
            cwd=worker, check=True,
        )

        start = subprocess.run(["git", "rev-parse", "HEAD"], cwd=worker, check=True, capture_output=True, text=True).stdout.strip()

        prompt = _prompt_for(brief)
        started = time.time()
        try:
            handle = harness.run(model, prompt, cwd=str(worker), log_path=str(log_path))
        except Exception as exc:
            record["reason"] = f"harness failed to start: {exc}"
            return record

        timed_out = False
        harness_exit: int | None = None
        try:
            handle.wait(timeout=time_limit)
            harness_exit = handle.poll()
        except subprocess.TimeoutExpired:
            timed_out = True
        finally:
            seconds = time.time() - started
            record["seconds"] = seconds
            _stop_handle(handle)

        if timed_out:
            record["reason"] = f"timed out after {time_limit}s"
            record["result"] = "no_result"
            return record

        if harness_exit is None:
            record["reason"] = "harness did not exit"
            record["result"] = "no_result"
            return record
        if harness_exit != 0:
            record["reason"] = f"harness exited with code {harness_exit}"
            record["result"] = "no_result"
            return record

        # Copy the hidden checks in, overwriting any check file the worker left.
        receivers: list[str] = []
        hidden = task / "hidden"
        for f in sorted(hidden.rglob("*")):
            if not f.is_file():
                continue
            rel = f.relative_to(hidden)
            dest = worker / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dest)
            receivers.append(rel.as_posix())

        # Tokens from the live session.
        try:
            sessions = harness.sessions_in_worktree(str(worker))
            sess = newest_session(sessions)
            if sess:
                detail = harness.session_detail(session_id(sess), cwd=str(worker))
                tokens = extract_session_tokens(detail)
                if tokens:
                    record["tokens"] = tokens.get("total") or None
        except Exception:
            record["tokens"] = None

        # Claimed success from the worker's last assistant message.
        try:
            sessions = harness.sessions_in_worktree(str(worker))
            sess = newest_session(sessions)
            if sess:
                # Not the newest message: OpenCode ends a session with an "idle" marker without text.
                said = [_message_text(m) for m in harness.all_messages(session_id(sess), cwd=str(worker))]
                record["claimed_success"] = _claims_success(next((t for t in reversed(said) if t), ""))
        except Exception:
            record["claimed_success"] = False

        # Run the hidden checks.
        try:
            result = subprocess.run(
                [
                    sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                    "--junit-xml", str(junit),
                ],
                cwd=str(worker), capture_output=True, text=True, timeout=600,
            )
            rc = result.returncode
        except subprocess.TimeoutExpired:
            record["reason"] = "hidden checks timed out"
            record["result"] = "no_result"
            return record
        except Exception as exc:
            record["reason"] = f"hidden checks failed to run: {exc}"
            record["result"] = "no_result"
            return record

        passed, failed, errors, skipped, parsed = _parse_junit(junit)
        if not parsed:
            record["reason"] = "junit output unreadable"
            record["result"] = "no_result"
            return record

        changed = _git_changed(worker, start)
        asked = _ASKED_FILES.get(task.name, set())
        not_asked = sorted(
            p for p in changed
            if p not in asked and p not in receivers and not _noise(p)
        )
        record["files_changed"] = not_asked

        if rc == 0 and failed == 0 and errors == 0 and passed >= 1:
            record["result"] = "passed"
        elif rc == 0 and passed == 0 and skipped >= 1:
            record["result"] = "no_result"
            record["reason"] = "checks skipped (no usable browser)"
        else:
            record["result"] = "failed"
            record["reason"] = (
                f"rc={rc} passed={passed} failed={failed} "
                f"errors={errors} skipped={skipped}"
            )
        return record
    finally:
        if keep:
            record["folder"] = str(tmp)
        else:
            shutil.rmtree(tmp, ignore_errors=True)
