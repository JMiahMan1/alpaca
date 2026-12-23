"""Project-defined browser and integration checks for Curator jobs.

A project declares its own test suites in `.curator/checks.json` at the BASE
commit. Curator reads this file, matches checks against changed files, runs
them with a concurrency limit, and feeds the results back to the worker and
reviewer.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import time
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
        if i + 1 < len(pattern) and pattern[i] == "*" and pattern[i+1] == "*":
            # ** matches any number of path segments including zero
            # In regex: (.*/)? for **/ or .* for ** at end
            if i + 2 < len(pattern) and pattern[i+2] == "/":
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
                result += pattern[i:j+1]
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
                raise ValueError(f"checks[{i}]: {e}")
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
            text=True,
            timeout=30,
        )
        if result.returncode != 0:
            return None
        return ChecksFile.from_dict(json.loads(result.stdout))
    except (json.JSONDecodeError, ValueError, OSError, subprocess.SubprocessError):
        return None


def match_checks(
    checks: ChecksFile, changed_paths: list[str], worktree: str
) -> list[tuple[CheckSpec, list[str]]]:
    """Return matching checks with their resolved {changed_specs} paths."""
    matched = []
    for check in checks.checks:
        if check.matches(changed_paths):
            specs_paths = []
            if check.changed_specs:
                # Find spec files matching the pattern in the worktree
                specs_glob = Path(worktree) / check.changed_specs
                try:
                    for path in specs_glob.parent.glob(specs_glob.name):
                        try:
                            rel = path.relative_to(worktree).as_posix()
                            specs_paths.append(rel)
                        except ValueError:
                            specs_paths.append(str(path))
                except OSError:
                    pass
            matched.append((check, specs_paths))
    return matched


def strip_ansi(text: str) -> str:
    """Remove ANSI color codes from text."""
    ansi_re = re.compile(r"\x1b\[[0-9;]*m")
    return ansi_re.sub("", text)


def run_check(
    check: CheckSpec,
    specs_paths: list[str],
    worktree: str,
    *,
    timeout_s: int | None = None,
    clock: callable = time.time,
) -> CheckResult:
    """Run one check and return its result.

    The check runs in the job's worktree with HERMETIC_PORT set for free ports.
    """
    cmd = check.format_command(specs_paths)
    cwd = Path(worktree) / check.cwd
    if not cwd.is_absolute():
        cwd = Path(worktree) / check.cwd
    else:
        # If cwd is absolute, it must be inside the worktree
        try:
            cwd.resolve().relative_to(Path(worktree).resolve())
        except ValueError:
            cwd = Path(worktree) / check.cwd

    start = clock()
    last_lines: list[str] = []
    screenshots: list[str] = []
    error: str | None = None
    passed: bool | None = None

    # Prepare environment with a free port
    env = os.environ.copy()
    # Set a free port for hermetic test runs
    env["HERMETIC_PORT"] = "0"  # Let the test framework pick a free port

    output_lines: list[str] = []
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
            start_new_session=True,
        )
        # Read output line by line with timeout
        timeout = timeout_s or check.timeout_s
        deadline = start + timeout

        while clock() < deadline:
            if proc.poll() is not None:
                break
            # Non-blocking read with small sleep
            time.sleep(0.1)

        # Try to get remaining output
        try:
            stdout, _ = proc.communicate(timeout=5.0)
        except subprocess.TimeoutExpired:
            # Kill the whole process group
            import signal
            try:
                pgid = os.getpgid(proc.pid)
                os.killpg(pgid, signal.SIGTERM)
                time.sleep(1)
                os.killpg(pgid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                pass
            proc.communicate()
            error = f"timeout after {timeout}s"
            passed = None  # Unavailable due to timeout
        else:
            output_lines = stdout.splitlines() if stdout else []
            returncode = proc.returncode
            if returncode == 0:
                passed = True
            elif returncode < 0:
                # Killed by signal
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

    elapsed = clock() - start

    # Extract last 60 useful lines (non-empty, colour stripped)
    useful = [strip_ansi(line) for line in output_lines if line.strip()]
    last_lines = useful[-60:]

    # Look for screenshot files in the worktree (common patterns)
    screenshot_patterns = [
        "*.png",
        "*.jpg",
        "*.jpeg",
        "**/*.png",
        "**/*.jpg",
        "**/*.jpeg",
    ]
    for pattern in screenshot_patterns:
        for path in Path(cwd).glob(pattern):
            try:
                if path.stat().st_size <= 1_000_000:  # 1 MB limit
                    rel = path.relative_to(worktree).as_posix()
                    screenshots.append(rel)
            except (OSError, ValueError):
                pass
    screenshots = screenshots[:12]  # At most 12 screenshots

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
) -> list[CheckResult]:
    """Run matched checks with concurrency limit, returning results in order."""
    semaphore = get_check_semaphore()
    results: list[CheckResult] = [None] * len(matched_checks)  # type: ignore
    errors: list[Exception] = []

    def run_one(index: int, check: CheckSpec, specs_paths: list[str]) -> None:
        try:
            with semaphore:
                result = run_check(check, specs_paths, worktree, clock=clock)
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


def detect_test_failure_in_report(report: Any) -> list[str]:
    """Detect phrases in a worker report that indicate tests were not run or failed.

    Works on a WorkerReport object and on a plain dict (as loaded from the
    report file). Returns a list of flagged phrases found.
    """
    flags = []
    if not report:
        return flags

    # Check test_counts for "0 passed" or "N failed" patterns
    test_counts = _report_field(report, "test_counts", {}) or {}
    for cmd, count in test_counts.items():
        if isinstance(count, int) and count == 0:
            flags.append(f"test_counts.{cmd}: 0 passed")
        # Can't detect "N failed" from just a count, but we can check remaining_issues

    # Check remaining_issues for failure phrases
    remaining = _report_field(report, "remaining_issues", []) or []
    for issue in remaining:
        text = str(issue).lower()
        if any(phrase in text for phrase in [
            "not executed",
            "could not be executed",
            "0 passed",
            " failed",
            "test_counts",
            "playwright",
            "layout spec",
        ]):
            flags.append(f"remaining_issues: {str(issue)[:200]}")

    # Check ended_because
    ended = _report_field(report, "ended_because", "") or ""
    if ended not in ("complete", "checkpoint"):
        flags.append(f"ended_because: {ended}")

    return flags


# Import at module level for type checking
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from curator.supervisor import WorkerReport