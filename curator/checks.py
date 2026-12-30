"""Project-defined browser and integration checks for Curator jobs.

A project declares its own test suites in `.curator/checks.json` at the BASE
commit. Curator reads this file, matches checks against changed files, runs
them with a concurrency limit, and feeds the results back to the worker and
reviewer.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class CheckSpec:
    """One check entry from .curator/checks.json."""

    name: str
    when_changed: list[str] = field(default_factory=list)
    run: list[str] = field(default_factory=list)
    changed_specs: str = ""
    cwd: str = "."
    timeout_s: int = 900

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CheckSpec:
        if not isinstance(data, dict):
            raise ValueError("check entry must be an object")
        name = data.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("check name must be a non-empty string")
        when_changed = data.get("when_changed") or []
        if not isinstance(when_changed, list):
            raise ValueError("when_changed must be a list of glob patterns")
        run = data.get("run") or []
        if not isinstance(run, list) or not all(isinstance(arg, str) for arg in run):
            raise ValueError("run must be a list of string arguments (no shell)")
        changed_specs = data.get("changed_specs") or ""
        if not isinstance(changed_specs, str):
            raise ValueError("changed_specs must be a string")
        cwd = data.get("cwd") or "."
        if not isinstance(cwd, str):
            raise ValueError("cwd must be a string")
        timeout_s = data.get("timeout_s") or 900
        if not isinstance(timeout_s, int) or timeout_s <= 0:
            raise ValueError("timeout_s must be a positive integer")
        return cls(
            name=name.strip(),
            when_changed=[str(p).strip() for p in when_changed if str(p).strip()],
            run=[str(arg) for arg in run],
            changed_specs=changed_specs.strip(),
            cwd=cwd.strip(),
            timeout_s=timeout_s,
        )

    def matches(self, changed_paths: list[str]) -> bool:
        """True if any changed path matches one of the when_changed patterns."""
        if not self.when_changed:
            return True
        for pattern in self.when_changed:
            # Convert glob pattern to regex
            regex = fnmatch_to_regex(pattern)
            for path in changed_paths:
                if re.search(regex, path):
                    return True
        return False

    def format_command(self, changed_specs_paths: list[str]) -> list[str]:
        """Format the run command, substituting {changed_specs} with matched spec files as separate arguments."""
        if not self.changed_specs:
            return self.run
        formatted = []
        for arg in self.run:
            if "{changed_specs}" in arg:
                # Split the argument on the placeholder and insert each spec path as a separate argument
                parts = arg.split("{changed_specs}")
                for i, part in enumerate(parts):
                    if part:
                        formatted.append(part)
                    if i < len(parts) - 1:
                        # Insert each spec path as a separate argument
                        formatted.extend(changed_specs_paths)
            else:
                formatted.append(arg)
        return formatted


def fnmatch_to_regex(pattern: str) -> str:
    """Convert a fnmatch-style glob pattern to a regex."""
    # Handle ** first (match any number of path segments)
    # Replace **/ with a special marker, then handle, then restore
    result = ""
    i = 0
    while i < len(pattern):
        # Check for ** pattern
        if i + 1 < len(pattern) and pattern[i] == "*" and pattern[i + 1] == "*":
            # ** matches any number of path segments including zero
            # In regex: (.*/)? for **/ or .* for ** at end
            if i + 2 < len(pattern) and pattern[i + 2] == "/":
                result += "(?:.*/)?"
                i += 3
            else:
                result += ".*"
                i += 2
        elif pattern[i] == "*":
            result += "[^/]*"
            i += 1
        elif pattern[i] == "?":
            result += "[^/]"
            i += 1
        elif pattern[i] == "[":
            # Character class - copy as-is until ]
            j = i + 1
            if j < len(pattern) and pattern[j] in "!^":
                j += 1
            while j < len(pattern) and pattern[j] != "]":
                j += 1
            if j < len(pattern):
                result += pattern[i : j + 1]
                i = j + 1
            else:
                result += "\\["
                i += 1
        elif pattern[i] in ".^$+{}()|\\":
            result += "\\" + pattern[i]
            i += 1
        else:
            result += pattern[i]
            i += 1
    return "^" + result + "$"


@dataclass
class ChecksFile:
    """Parsed and validated .curator/checks.json."""

    checks: list[CheckSpec] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ChecksFile:
        if not isinstance(data, dict):
            raise ValueError("checks.json must be an object")
        raw_checks = data.get("checks")
        if not isinstance(raw_checks, list):
            raise ValueError("checks.json must have a 'checks' array")
        checks = []
        for i, entry in enumerate(raw_checks):
            try:
                checks.append(CheckSpec.from_dict(entry))
            except ValueError as e:
                raise ValueError(f"checks[{i}]: {e}") from e
        # Duplicate name check
        seen = set()
        for check in checks:
            if check.name in seen:
                raise ValueError(f"duplicate check name: {check.name}")
            seen.add(check.name)
        return cls(checks=checks)


@dataclass
class CheckResult:
    """Result of running one check."""

    name: str
    passed: bool | None  # None = unavailable, True = passed, False = failed
    seconds: float
    last_lines: list[str]
    screenshots: list[str] = field(default_factory=list)
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "passed": self.passed,
            "seconds": round(self.seconds, 2),
            "last_lines": self.last_lines,
            "screenshots": self.screenshots,
            "error": self.error,
        }


# Global semaphore for limiting concurrent check runs
_CHECK_SEMAPHORE: threading.Semaphore | None = None
_CHECK_SEMAPHORE_LOCK = threading.Lock()


def get_check_semaphore() -> threading.Semaphore:
    """Get or create the global semaphore for check concurrency."""
    global _CHECK_SEMAPHORE
    with _CHECK_SEMAPHORE_LOCK:
        if _CHECK_SEMAPHORE is None:
            limit = int(os.environ.get("CURATOR_CHECKS_AT_ONCE", "2"))
            _CHECK_SEMAPHORE = threading.Semaphore(max(1, limit))
        return _CHECK_SEMAPHORE


def read_checks_file(worktree: str, base_sha: str | None) -> ChecksFile | None:
    """Read .curator/checks.json from the BASE commit (or worktree if no base_sha).

    Returns None if the file does not exist or is invalid.
    """
    if not base_sha:
        path = Path(worktree) / ".curator" / "checks.json"
        if not path.is_file():
            return None
        try:
            return ChecksFile.from_dict(json.loads(path.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, ValueError, OSError):
            return None

    # Read from base_sha using git show
    try:
        result = subprocess.run(
            ["git", "show", f"{base_sha}:.curator/checks.json"],
            cwd=worktree,
            capture_output=True,
            text=True, errors="replace",
            timeout=30,
        )
        if result.returncode != 0:
            return None
        return ChecksFile.from_dict(json.loads(result.stdout))
    except (json.JSONDecodeError, ValueError, OSError, subprocess.SubprocessError):
        return None


def match_checks(checks: ChecksFile, changed_paths: list[str], worktree: str) -> list[tuple[CheckSpec, list[str]]]:
    """Return matching checks with their resolved {changed_specs} paths.

    Only spec files that are in changed_paths and match changed_specs are
    included. When a check asks for changed specs and none changed, the check
    is left out.
    """
    matched: list[tuple[CheckSpec, list[str]]] = []
    for check in checks.checks:
        if not check.matches(changed_paths):
            continue
        specs_paths: list[str] = []
        if check.changed_specs:
            pattern_re = fnmatch_to_regex(check.changed_specs)
            for changed in changed_paths:
                if re.search(pattern_re, changed):
                    specs_paths.append(changed)
            # When a check asks for changed specs and none changed, leave the check out
            if not specs_paths:
                continue
        matched.append((check, specs_paths))
    return matched


def strip_ansi(text: str) -> str:
    """Remove ANSI color codes from text."""
    ansi_re = re.compile(r"\x1b\[[0-9;]*m")
    return ansi_re.sub("", text)


def _free_hermetic_port() -> str:
    """Return a real free local TCP port as a string."""
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return str(sock.getsockname()[1])


def _worktree_venv_site_packages(root: Path, cwd: Path) -> list[str]:
    """Return existing ``.venv`` site-packages folders inside the job worktree.

    Jobs install missing test dependencies (e.g. Flask for Alpaca web/arcade tests)
    into ``.venv`` inside their own worktree as instructed. Appending those
    site-packages folders to ``PYTHONPATH`` lets the container's own trusted
    ``python3`` import them without executing job-writable binaries from ``.venv/bin``.
    """
    found: list[str] = []
    for base in dict.fromkeys((cwd, root)):
        venv = base / ".venv"
        if not (venv / "pyvenv.cfg").is_file():
            continue
        for sp in sorted(venv.glob("lib/python*/site-packages")):
            if sp.is_dir():
                found.append(str(sp))
    return found


def _sanitized_check_env(
    worktree_root: Path | None = None,
    check_cwd: Path | None = None,
    base_sha: str | None = None,
) -> dict[str, str]:
    """Build env for a check: only the names the tools need, plus a real free port.

    Live addresses and settings (e.g. gateway URLs) are not passed. Secret names
    are removed as a second guard. HERMETIC_PORT is this function's own setting.
    CURATOR_BASE_SHA is passed so checks can fall back when origin branch is unavailable.
    """
    allowed_names = {"PATH", "HOME", "USER", "LANG", "TZ", "TMPDIR", "PYTHONPATH", "VIRTUAL_ENV", "CI"}
    prefixes = ("LC_", "NODE_", "npm_", "PLAYWRIGHT_")
    env = {}
    for key, value in os.environ.items():
        if key in allowed_names or any(key.startswith(p) for p in prefixes):
            env[key] = value
    for key in list(env.keys()):
        upper = key.upper()
        if upper == "CURATOR_TOKEN" or upper.endswith(("_TOKEN", "_KEY", "_SECRET", "_PASSWORD")):
            env.pop(key, None)
    if worktree_root is not None:
        venv_paths = _worktree_venv_site_packages(worktree_root, check_cwd or worktree_root)
        if venv_paths:
            existing = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
            env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys([*existing, *venv_paths]))
    env["HERMETIC_PORT"] = _free_hermetic_port()
    env["CURATOR_CONFINE_SHELL"] = "/tmp/curator-confine-of-a-check"
    if base_sha:
        env["CURATOR_BASE_SHA"] = base_sha
    return env


def _collect_screenshots(worktree: str, cwd: Path, started_at: float) -> list[str]:
    """Collect screenshots written after started_at, skipping node_modules and .git."""
    exts = {".png", ".jpg", ".jpeg"}
    skip_dirs = {"node_modules", ".git"}
    found: list[str] = []
    root = Path(cwd)
    try:
        root_resolved = root.resolve()
    except OSError:
        root_resolved = root
    # Walk without descending into node_modules or .git.
    for dirpath, dirnames, filenames in os.walk(root_resolved):
        dirnames[:] = [d for d in dirnames if d not in skip_dirs]
        for name in filenames:
            if Path(name).suffix.lower() not in exts:
                continue
            path = Path(dirpath) / name
            try:
                st = path.stat()
            except OSError:
                continue
            if st.st_mtime < started_at:
                continue
            if st.st_size > 1_000_000:
                continue
            try:
                rel = path.resolve().relative_to(Path(worktree).resolve()).as_posix()
            except (OSError, ValueError):
                continue
            found.append(rel)
    # Deterministic order, newest-ish last not required; cap at 12.
    found = sorted(set(found))
    return found[:12]


def run_check(
    check: CheckSpec,
    specs_paths: list[str],
    worktree: str,
    *,
    timeout_s: int | None = None,
    clock: callable = time.time,
    base_sha: str | None = None,
) -> CheckResult:
    """Run one check and return its result.

    The check runs in the job's worktree with HERMETIC_PORT set to a real free port.
    Output is read while the check runs so a chatty check cannot block on a full pipe.
    The base_sha is passed in the environment as CURATOR_BASE_SHA so checks can fall back
    to it when origin branch is unavailable (BUG 2).
    """
    import signal

    root = Path(worktree).resolve()
    cwd = (root / check.cwd).resolve()
    if not cwd.is_relative_to(root):
        return CheckResult(check.name, None, 0.0, [], error=f"folder outside the job: {check.cwd}")
    # The check runs in its own folder, so it gets the spec paths as seen from there.
    cmd = check.format_command([os.path.relpath(root / spec, cwd) for spec in specs_paths])

    start = clock()
    start_wall = time.time()
    last_lines: list[str] = []
    screenshots: list[str] = []
    error: str | None = None
    passed: bool | None = None

    env = _sanitized_check_env(root, cwd, base_sha)

    output_chunks: deque[str] = deque(maxlen=2000)
    proc: subprocess.Popen[str] | None = None
    reader: threading.Thread | None = None
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True, errors="replace",
            env=env,
            start_new_session=True,
        )
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.setpriority(os.PRIO_PGRP, proc.pid, 15)

        def _drain_output() -> None:
            try:
                assert proc is not None and proc.stdout is not None
                for line in proc.stdout:
                    output_chunks.append(line)
            except Exception:
                pass

        reader = threading.Thread(target=_drain_output, daemon=True)
        reader.start()

        timeout = timeout_s or check.timeout_s
        deadline = start + timeout

        while clock() < deadline:
            if proc.poll() is not None:
                break
            time.sleep(0.1)

        if proc.poll() is None:
            # Timed out: kill the whole process group
            try:
                pgid = os.getpgid(proc.pid)
                os.killpg(pgid, signal.SIGTERM)
                time.sleep(1)
                with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                    os.killpg(pgid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                with contextlib.suppress(Exception):
                    proc.kill()
            with contextlib.suppress(Exception):
                proc.wait(timeout=5.0)
            reader.join(timeout=5.0)
            error = f"timeout after {timeout}s"
            passed = None
        else:
            reader.join(timeout=5.0)
            returncode = proc.returncode
            if returncode == 0:
                passed = True
            elif returncode is not None and returncode < 0:
                passed = None
                error = f"killed by signal {-returncode}"
            else:
                passed = False

    except FileNotFoundError:
        error = f"command not found: {cmd[0]}"
        passed = None  # Unavailable - tool missing
    except PermissionError:
        error = f"permission denied: {cmd[0]}"
        passed = None
    except OSError as e:
        error = f"failed to start: {e}"
        passed = None
    finally:
        if proc is not None:
            # Clean up any orphaned child processes in the check's process group
            # (e.g. a dev server spawned by Playwright) so ports and FDs never leak.
            with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                os.killpg(proc.pid, signal.SIGTERM)
            if proc.stdout is not None:
                with contextlib.suppress(Exception):
                    proc.stdout.close()
        if reader is not None and reader.is_alive():
            reader.join(timeout=2.0)

    elapsed = clock() - start

    output_lines = "".join(output_chunks).splitlines() if output_chunks else []
    # Extract last 60 useful lines (non-empty, colour stripped)
    useful = [strip_ansi(line) for line in output_lines if line.strip()]
    last_lines = useful[-60:]

    screenshots = _collect_screenshots(worktree, cwd, start_wall)

    return CheckResult(
        name=check.name,
        passed=passed,
        seconds=elapsed,
        last_lines=last_lines,
        screenshots=screenshots,
        error=error,
    )


def run_checks_concurrently(
    matched_checks: list[tuple[CheckSpec, list[str]]],
    worktree: str,
    *,
    clock: callable = time.time,
    base_sha: str | None = None,
) -> list[CheckResult]:
    """Run matched checks with concurrency limit, returning results in order.

    The base_sha is passed to each check so they can fall back to it when
    origin branch is unavailable (BUG 2).
    """
    semaphore = get_check_semaphore()
    results: list[CheckResult] = [None] * len(matched_checks)  # type: ignore
    errors: list[Exception] = []

    def run_one(index: int, check: CheckSpec, specs_paths: list[str]) -> None:
        try:
            with semaphore:
                result = run_check(check, specs_paths, worktree, clock=clock, base_sha=base_sha)
                results[index] = result
        except Exception as e:
            errors.append(e)
            results[index] = CheckResult(
                name=check.name,
                passed=None,
                seconds=0.0,
                last_lines=[],
                error=f"internal error: {e}",
            )

    threads = []
    for i, (check, specs_paths) in enumerate(matched_checks):
        t = threading.Thread(target=run_one, args=(i, check, specs_paths), daemon=True)
        threads.append(t)
        t.start()

    for t in threads:
        t.join()

    if errors:
        # Log but don't raise - individual results capture the errors
        pass

    return results


def _report_field(report: Any, name: str, default: Any) -> Any:
    """Read one field from a WorkerReport object or a plain dict."""
    if isinstance(report, dict):
        return report.get(name, default)
    return getattr(report, name, default)


_RUNS_TESTS = re.compile(r"(?i)test|spec|jest|mocha|playwright|cypress|gradle")
#: Their arguments may well be test files: `ruff check tests/test_a.py`.
_RUNS_NONE = re.compile(r"(?i)\b(ruff|eslint|tsc|mypy|pyright|prettier|markdownlint\S*|py_compile|git)\b")


def detect_test_failure_in_report(report: Any) -> list[str]:
    """Detect phrases in a worker report that indicate tests were not run or failed.

    Works on a WorkerReport object and on a plain dict (as loaded from the
    report file). Returns a list of flagged phrases found.
    """
    flags: list[str] = []
    if not report:
        return flags

    # Check test_counts for 0 passed (defensive against malformed LLM types)
    test_counts = _report_field(report, "test_counts", {})
    if isinstance(test_counts, dict):
        for cmd, count in test_counts.items():
            cmd_str = str(cmd)
            if re.search(r"(?:^|[\s_./-])(?:fail|failed|error|errors|skip|skipped)(?:$|[\s_./-])", cmd_str, re.IGNORECASE):
                continue
            # A command that runs no tests has none that passed: `git diff --check` is not a failure.
            if count == 0 and not isinstance(count, bool) and _RUNS_TESTS.search(cmd_str) and not _RUNS_NONE.search(cmd_str):
                flags.append(f"test_counts.{cmd_str}: 0 passed")

    # Check remaining_issues for failure phrases (only the explicit ones)
    remaining = _report_field(report, "remaining_issues", [])
    if isinstance(remaining, str):
        remaining = [remaining]
    if isinstance(remaining, list):
        for issue in remaining:
            text = str(issue)
            lower = text.lower()
            if "not executed" in lower or "could not be executed" in lower:
                flags.append(f"remaining_issues: {text[:200]}")
                continue
            if re.search(r"\b0\s+passed\b", lower):
                flags.append(f"remaining_issues: {text[:200]}")
                continue
            # "<number above 0> failed" - match a positive integer followed by "failed"
            if re.search(r"(?<!\d)([1-9]\d*)\s+failed\b", lower):
                flags.append(f"remaining_issues: {text[:200]}")

    # ended_because: missing or empty is NOT a failure (per brief)
    return flags
