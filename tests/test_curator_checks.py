"""Tests for project-defined checks (.curator/checks.json)."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import pytest

from curator.checks import (
    ChecksFile,
    CheckSpec,
    detect_test_failure_in_report,
    fnmatch_to_regex,
    match_checks,
    read_checks_file,
    run_check,
    run_checks_concurrently,
)
from curator.supervisor import WorkerReport
from tests.curator_fakes import Clock, FakeHarness, commit_file, git_head, init_worktree


def test_fnmatch_to_regex():
    # * matches any chars except / (single path segment)
    assert fnmatch_to_regex("*.py") == "^[^/]*\\.py$"
    # ** matches any number of path segments
    assert fnmatch_to_regex("services/ui/**/*.ts") == "^services/ui/(?:.*/)?[^/]*\\.ts$"
    assert fnmatch_to_regex("**/*.py") == "^(?:.*/)?[^/]*\\.py$"
    assert fnmatch_to_regex("src/**/test.py") == "^src/(?:.*/)?test\\.py$"
    # ? matches single char except /
    assert fnmatch_to_regex("test_?.py") == "^test_[^/]\\.py$"
    # Character class is preserved as a regex character class
    assert fnmatch_to_regex("[abc].txt") == "^[abc]\\.txt$"
    # Normal file
    assert fnmatch_to_regex("normal_file.py") == "^normal_file\\.py$"


def test_check_spec_from_dict():
    spec = CheckSpec.from_dict(
        {
            "name": "browser tests",
            "when_changed": ["src/**", "e2e/**"],
            "run": ["npx", "playwright", "test", "{changed_specs}"],
            "changed_specs": "e2e/**/*.spec.ts",
            "cwd": "frontend",
            "timeout_s": 600,
        }
    )
    assert spec.name == "browser tests"
    assert spec.when_changed == ["src/**", "e2e/**"]
    assert spec.run == ["npx", "playwright", "test", "{changed_specs}"]
    assert spec.changed_specs == "e2e/**/*.spec.ts"
    assert spec.cwd == "frontend"
    assert spec.timeout_s == 600


def test_check_spec_defaults():
    spec = CheckSpec.from_dict({"name": "simple", "run": ["echo", "hello"]})
    assert spec.name == "simple"
    assert spec.when_changed == []
    assert spec.run == ["echo", "hello"]
    assert spec.changed_specs == ""
    assert spec.cwd == "."
    assert spec.timeout_s == 900


def test_check_spec_validation_errors():
    with pytest.raises(ValueError, match="name must be a non-empty string"):
        CheckSpec.from_dict({"name": "", "run": ["echo"]})
    with pytest.raises(ValueError, match="run must be a list"):
        CheckSpec.from_dict({"name": "x", "run": "echo"})
    with pytest.raises(ValueError, match="timeout_s must be a positive integer"):
        CheckSpec.from_dict({"name": "x", "run": ["echo"], "timeout_s": -1})


def test_checks_file_from_dict():
    checks = ChecksFile.from_dict(
        {
            "checks": [
                {"name": "check1", "run": ["echo", "1"]},
                {"name": "check2", "run": ["echo", "2"], "when_changed": ["src/**"]},
            ]
        }
    )
    assert len(checks.checks) == 2
    assert checks.checks[0].name == "check1"
    assert checks.checks[1].when_changed == ["src/**"]

    with pytest.raises(ValueError, match="duplicate check name"):
        ChecksFile.from_dict(
            {
                "checks": [
                    {"name": "check1", "run": ["echo", "1"]},
                    {"name": "check1", "run": ["echo", "2"]},
                ]
            }
        )


def test_check_spec_matches():
    spec = CheckSpec.from_dict(
        {
            "name": "browser",
            "when_changed": ["services/ui/**", "tests/**"],
            "run": ["echo"],
        }
    )
    assert spec.matches(["services/ui/src/app.tsx", "backend/main.py"])
    assert spec.matches(["tests/e2e/test.spec.ts"])
    assert not spec.matches(["docs/readme.md", "backend/main.py"])
    # Empty when_changed matches everything
    spec_always = CheckSpec.from_dict({"name": "always", "run": ["echo"]})
    assert spec_always.matches([])
    assert spec_always.matches(["any/path"])


def test_check_spec_format_command():
    spec = CheckSpec.from_dict(
        {
            "name": "test",
            "run": ["npx", "playwright", "test", "{changed_specs}", "--reporter=line"],
            "changed_specs": "e2e/**/*.spec.ts",
        }
    )
    cmd = spec.format_command(["e2e/a.spec.ts", "e2e/b.spec.ts"])
    # The {changed_specs} placeholder is replaced with the space-joined paths
    # Implementation splits on {changed_specs} and inserts the paths
    assert "npx" in cmd
    assert "playwright" in cmd
    assert "e2e/a.spec.ts" in cmd
    assert "e2e/b.spec.ts" in cmd


def test_read_checks_file_from_worktree(tmp_path):
    worktree = init_worktree(tmp_path / "wt")
    checks_dir = Path(worktree) / ".curator"
    checks_dir.mkdir()
    checks_file = checks_dir / "checks.json"
    checks_file.write_text(json.dumps({"checks": [{"name": "test", "run": ["echo", "hello"]}]}))
    result = read_checks_file(worktree, None)
    assert result is not None
    assert len(result.checks) == 1
    assert result.checks[0].name == "test"


def test_read_checks_file_from_base_sha(tmp_path):
    worktree = init_worktree(tmp_path / "wt")
    checks_dir = Path(worktree) / ".curator"
    checks_dir.mkdir()
    checks_file = checks_dir / "checks.json"
    checks_file.write_text(json.dumps({"checks": [{"name": "from_base", "run": ["echo", "base"]}]}))
    # Commit the file
    subprocess.run(["git", "add", ".curator/checks.json"], cwd=worktree, check=True)
    subprocess.run(["git", "commit", "-m", "add checks"], cwd=worktree, check=True)
    base_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=worktree, capture_output=True, text=True, check=True
    ).stdout.strip()

    # Modify the file in worktree
    checks_file.write_text(json.dumps({"checks": [{"name": "modified", "run": ["echo", "modified"]}]}))

    # Read from base_sha should get the committed version
    result = read_checks_file(worktree, base_sha)
    assert result is not None
    assert len(result.checks) == 1
    assert result.checks[0].name == "from_base"


def test_read_checks_file_missing(tmp_path):
    worktree = init_worktree(tmp_path / "wt")
    result = read_checks_file(worktree, None)
    assert result is None


def test_match_checks(tmp_path):
    worktree = init_worktree(tmp_path / "wt")
    checks = ChecksFile.from_dict(
        {
            "checks": [
                {
                    "name": "ui_tests",
                    "when_changed": ["src/ui/**"],
                    "run": ["echo"],
                    "changed_specs": "e2e/ui/**/*.spec.ts",
                },
                {
                    "name": "api_tests",
                    "when_changed": ["src/api/**"],
                    "run": ["echo"],
                    "changed_specs": "e2e/api/**/*.spec.ts",
                },
                {"name": "always_run", "run": ["echo"]},
            ]
        }
    )
    # Include changed spec files so checks that ask for changed_specs are selected
    changed = [
        "src/ui/component.tsx",
        "e2e/ui/button.spec.ts",
        "src/api/handler.py",
        "e2e/api/users.spec.ts",
        "README.md",
    ]
    matched = match_checks(checks, changed, worktree)
    assert len(matched) == 3
    names = [c.name for c, _ in matched]
    assert "ui_tests" in names
    assert "api_tests" in names
    assert "always_run" in names
    # Specs are filtered to changed spec files only (not every spec in the folder)
    ui_specs = next(s for c, s in matched if c.name == "ui_tests")
    assert ui_specs == ["e2e/ui/button.spec.ts"]
    api_specs = next(s for c, s in matched if c.name == "api_tests")
    assert api_specs == ["e2e/api/users.spec.ts"]


def test_run_check_success(tmp_path):
    worktree = init_worktree(tmp_path / "wt")
    spec = CheckSpec.from_dict({"name": "success", "run": ["echo", "hello"]})
    result = run_check(spec, [], worktree)
    assert result.passed is True
    assert result.name == "success"
    assert result.seconds > 0
    assert result.error is None


def test_run_check_failure(tmp_path):
    worktree = init_worktree(tmp_path / "wt")
    spec = CheckSpec.from_dict({"name": "fail", "run": ["false"]})
    result = run_check(spec, [], worktree)
    assert result.passed is False
    assert result.name == "fail"


def test_run_check_unavailable_command_not_found(tmp_path):
    worktree = init_worktree(tmp_path / "wt")
    spec = CheckSpec.from_dict({"name": "missing", "run": ["/nonexistent/command_xyz"]})
    result = run_check(spec, [], worktree)
    assert result.passed is None  # Unavailable
    assert result.error is not None
    assert "command not found" in result.error.lower()


def test_run_check_timeout(tmp_path):
    worktree = init_worktree(tmp_path / "wt")
    spec = CheckSpec.from_dict({"name": "hang", "run": ["sleep", "10"], "timeout_s": 1})
    result = run_check(spec, [], worktree, timeout_s=1)
    assert result.passed is None  # Unavailable due to timeout
    assert result.error is not None
    assert "timeout" in result.error.lower()


def test_run_check_screenshots_collected(tmp_path):
    worktree = init_worktree(tmp_path / "wt")
    # Screenshot must be written after the check started (brief rule).
    spec = CheckSpec.from_dict(
        {
            "name": "screenshot_test",
            "run": ["python3", "-c", "open('test.png','wb').write(b'fake png data')"],
            "timeout_s": 30,
        }
    )
    result = run_check(spec, [], worktree)
    assert "test.png" in result.screenshots


def test_run_checks_concurrently(tmp_path):
    worktree = init_worktree(tmp_path / "wt")
    spec1 = CheckSpec.from_dict({"name": "check1", "run": ["sleep", "0.1"]})
    spec2 = CheckSpec.from_dict({"name": "check2", "run": ["sleep", "0.1"]})
    spec3 = CheckSpec.from_dict({"name": "check3", "run": ["sleep", "0.1"]})
    matched = [(spec1, []), (spec2, []), (spec3, [])]
    start = time.time()
    results = run_checks_concurrently(matched, worktree)
    elapsed = time.time() - start
    # With default concurrency of 2, 3 checks of 0.1s should take ~0.2s, not 0.3s
    assert elapsed < 0.5
    assert len(results) == 3
    assert all(r.passed for r in results)
    # Results should be in order
    assert results[0].name == "check1"
    assert results[1].name == "check2"
    assert results[2].name == "check3"


def test_detect_test_failure_in_report_no_flags():
    report = WorkerReport(
        test_counts={"pytest": 10},
        checklist=[{"item": "fix", "status": "done"}],
        ended_because="complete",
    )
    flags = detect_test_failure_in_report(report)
    assert flags == []


def test_detect_test_failure_in_report_zero_passed():
    report = WorkerReport(
        test_counts={"pytest": 0},
        checklist=[{"item": "fix", "status": "done"}],
        ended_because="complete",
    )
    flags = detect_test_failure_in_report(report)
    assert any("0 passed" in f for f in flags)


def test_detect_test_failure_in_report_not_executed():
    report = WorkerReport(
        test_counts={"pytest": 5},
        checklist=[{"item": "fix", "status": "done"}],
        remaining_issues=["Playwright layout spec was added but not executed"],
        ended_because="complete",
    )
    flags = detect_test_failure_in_report(report)
    assert any("not executed" in f for f in flags)


def test_detect_test_failure_in_report_ended_because_not_complete():
    # Per brief: missing or empty ended_because is not a failure. The flag list is
    # exhaustive (count 0, "not executed", "could not be executed", "0 passed",
    # "<number above 0> failed"), so other ended_because values are also not flagged.
    report = WorkerReport(
        test_counts={"pytest": 10},
        checklist=[{"item": "fix", "status": "done"}],
        ended_because="max_context",
    )
    flags = detect_test_failure_in_report(report)
    assert not any("ended_because" in f for f in flags)


def test_detect_test_failure_in_report_brief_rules():
    # Missing or empty ended_because is NOT a failure
    assert (
        detect_test_failure_in_report({"test_counts": {"pytest": 5}, "remaining_issues": [], "ended_because": ""}) == []
    )
    assert (
        detect_test_failure_in_report({"test_counts": {"pytest": 5}, "remaining_issues": [], "ended_because": None})
        == []
    )
    assert detect_test_failure_in_report({"test_counts": {"pytest": 5}, "remaining_issues": []}) == []

    # "playwright", "layout spec", "test_counts" or bare "failed" in remaining_issues is NOT a failure
    assert (
        detect_test_failure_in_report(
            {
                "test_counts": {"pytest": 5},
                "remaining_issues": ["Playwright layout spec needs manual review"],
                "ended_because": "complete",
            }
        )
        == []
    )
    assert (
        detect_test_failure_in_report(
            {
                "test_counts": {"pytest": 5},
                "remaining_issues": ["test_counts were not collected"],
                "ended_because": "complete",
            }
        )
        == []
    )
    assert (
        detect_test_failure_in_report(
            {"test_counts": {"pytest": 5}, "remaining_issues": ["no test failed"], "ended_because": "complete"}
        )
        == []
    )

    # These SHOULD be flagged
    flags = detect_test_failure_in_report(
        {"test_counts": {"pytest": 0}, "remaining_issues": [], "ended_because": "complete"}
    )
    assert any("0 passed" in f or "0" in f for f in flags)

    flags = detect_test_failure_in_report(
        {
            "test_counts": {"pytest": 5},
            "remaining_issues": ["tests not executed due to missing dep"],
            "ended_because": "complete",
        }
    )
    assert any("not executed" in f for f in flags)

    flags = detect_test_failure_in_report(
        {"test_counts": {"pytest": 5}, "remaining_issues": ["could not be executed"], "ended_because": "complete"}
    )
    assert any("could not be executed" in f for f in flags)

    flags = detect_test_failure_in_report(
        {
            "test_counts": {"pytest": 5},
            "remaining_issues": ["0 passed, something went wrong"],
            "ended_because": "complete",
        }
    )
    assert any("0 passed" in f for f in flags)

    flags = detect_test_failure_in_report(
        {"test_counts": {"pytest": 5}, "remaining_issues": ["3 failed in suite"], "ended_because": "complete"}
    )
    assert any("3 failed" in f for f in flags)


def test_match_checks_only_changed_specs(tmp_path):
    worktree = init_worktree(tmp_path / "wt")
    e2e = Path(worktree) / "e2e"
    e2e.mkdir()
    (e2e / "a.spec.ts").write_text("test a")
    (e2e / "b.spec.ts").write_text("test b")
    (e2e / "c.spec.ts").write_text("test c")

    checks = ChecksFile.from_dict(
        {
            "checks": [
                {
                    "name": "ui",
                    "when_changed": ["src/ui/**"],
                    "run": ["npx", "playwright", "test", "{changed_specs}"],
                    "changed_specs": "e2e/**/*.spec.ts",
                }
            ]
        }
    )
    # Only a.spec.ts was changed (plus a src file that triggers the check)
    changed = ["src/ui/app.tsx", "e2e/a.spec.ts"]
    matched = match_checks(checks, changed, worktree)
    assert len(matched) == 1
    _spec, specs_paths = matched[0]
    # Only the changed spec should be included, not all specs in folder
    assert specs_paths == ["e2e/a.spec.ts"]


def test_match_checks_skips_when_no_changed_specs_match(tmp_path):
    worktree = init_worktree(tmp_path / "wt")
    e2e = Path(worktree) / "e2e"
    e2e.mkdir()
    (e2e / "a.spec.ts").write_text("test a")

    checks = ChecksFile.from_dict(
        {
            "checks": [
                {
                    "name": "ui",
                    "when_changed": ["src/ui/**"],
                    "run": ["npx", "playwright", "test", "{changed_specs}"],
                    "changed_specs": "e2e/**/*.spec.ts",
                }
            ]
        }
    )
    # src/ui changed but no spec file changed
    changed = ["src/ui/app.tsx"]
    matched = match_checks(checks, changed, worktree)
    # When a check asks for changed specs and none changed, leave the check out
    assert matched == []


def test_run_check_reads_output_while_running(tmp_path):
    """A check that prints more than 64 KB must not deadlock on a full pipe."""
    worktree = init_worktree(tmp_path / "wt")
    # Print ~128KB then exit 0. With a pipe nobody reads, the child blocks
    # after ~64KB and the current code only drains after the deadline.
    script = "import sys; sys.stdout.write('x' * 131072 + '\\n'); print('done')"
    spec = CheckSpec.from_dict({"name": "big_output", "run": ["python3", "-c", script], "timeout_s": 30})
    started = time.time()
    result = run_check(spec, [], worktree, timeout_s=30)
    elapsed = time.time() - started
    assert result.passed is True
    assert result.error is None
    # Must complete well before the 30s timeout; the old code waits until deadline.
    assert elapsed < 10, f"took {elapsed:.1f}s, likely blocked on unread pipe"


def test_run_check_strips_secret_and_live_address_env_and_sets_free_port(tmp_path):
    """Check env passes only the names the tools need: not tokens, keys,
    secrets, live addresses or any other name; HERMETIC_PORT is the function's
    own setting and must be a real free port."""
    worktree = init_worktree(tmp_path / "wt")
    saved = {}

    def set_env(key, value):
        saved[key] = os.environ.get(key)
        os.environ[key] = value

    set_env("CURATOR_TOKEN", "secret-token")
    set_env("MY_API_KEY", "secret-key")
    set_env("SOMETHING_SECRET", "secret-secret")
    set_env("DB_PASSWORD", "secret-password")
    set_env("MY_LIVE_ADDRESS", "http://made-up.example.invalid")
    set_env("MY_RANDOM_VALUE", "random-value")
    set_env("npm_secret", "second-guard-secret")
    set_env("LANG", "en_US.UTF-8")
    set_env("LC_ALL", "en_US.UTF-8")
    set_env("NODE_ENV", "test-node-env")
    set_env("npm_config_cache", "/made-up/npm-cache")
    set_env("CI", "true")
    try:
        script = (
            "import os, json; print(json.dumps({"
            "'CURATOR_TOKEN': os.environ.get('CURATOR_TOKEN'),"
            "'MY_API_KEY': os.environ.get('MY_API_KEY'),"
            "'SOMETHING_SECRET': os.environ.get('SOMETHING_SECRET'),"
            "'DB_PASSWORD': os.environ.get('DB_PASSWORD'),"
            "'MY_LIVE_ADDRESS': os.environ.get('MY_LIVE_ADDRESS'),"
            "'MY_RANDOM_VALUE': os.environ.get('MY_RANDOM_VALUE'),"
            "'npm_secret': os.environ.get('npm_secret'),"
            "'LANG': os.environ.get('LANG'),"
            "'LC_ALL': os.environ.get('LC_ALL'),"
            "'NODE_ENV': os.environ.get('NODE_ENV'),"
            "'npm_config_cache': os.environ.get('npm_config_cache'),"
            "'CI': os.environ.get('CI'),"
            "'HERMETIC_PORT': os.environ.get('HERMETIC_PORT'),"
            "}))"
        )
        spec = CheckSpec.from_dict({"name": "env_check", "run": ["python3", "-c", script], "timeout_s": 30})
        result = run_check(spec, [], worktree, timeout_s=30)
        assert result.passed is True
        output = "\n".join(result.last_lines)
        data = json.loads(output)
        assert data["CURATOR_TOKEN"] is None
        assert data["MY_API_KEY"] is None
        assert data["SOMETHING_SECRET"] is None
        assert data["DB_PASSWORD"] is None
        assert data["MY_LIVE_ADDRESS"] is None
        assert data["MY_RANDOM_VALUE"] is None
        assert data["npm_secret"] is None
        assert data["LANG"] == "en_US.UTF-8"
        assert data["LC_ALL"] == "en_US.UTF-8"
        assert data["NODE_ENV"] == "test-node-env"
        assert data["npm_config_cache"] == "/made-up/npm-cache"
        assert data["CI"] == "true"
        port = int(data["HERMETIC_PORT"])
        assert port > 0
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def test_run_check_screenshots_filtered(tmp_path):
    worktree = init_worktree(tmp_path / "wt")
    # Old screenshot (before check)
    old = Path(worktree) / "old.png"
    old.write_bytes(b"old")
    old_time = time.time() - 3600
    os.utime(old, (old_time, old_time))
    # Screenshot in node_modules (should be ignored)
    nm = Path(worktree) / "node_modules" / "pkg"
    nm.mkdir(parents=True)
    (nm / "bad.png").write_bytes(b"bad")
    # Screenshot in .git (should be ignored)
    git_dir = Path(worktree) / ".git" / "stuff"
    git_dir.mkdir(parents=True, exist_ok=True)
    (git_dir / "bad2.png").write_bytes(b"bad2")

    spec = CheckSpec.from_dict(
        {"name": "screenshot_test", "run": ["sh", "-c", "sleep 0.1; printf new > new.png"], "timeout_s": 30}
    )
    result = run_check(spec, [], worktree, timeout_s=30)
    assert "new.png" in result.screenshots
    assert "old.png" not in result.screenshots
    assert not any("node_modules" in s for s in result.screenshots)
    assert not any(".git/" in s or s.startswith(".git") for s in result.screenshots)


def test_verify_completion_runs_checks(tmp_path, monkeypatch):
    from curator.store import Store
    from curator.supervisor import Supervisor, SupervisorConfig
    from tests.curator_fakes import local_route_row

    monkeypatch.chdir(tmp_path)
    worktree = init_worktree(tmp_path / "wt")

    # Create .curator/checks.json with a passing check
    checks_dir = Path(worktree) / ".curator"
    checks_dir.mkdir()
    checks_file = checks_dir / "checks.json"
    checks_file.write_text(
        json.dumps({"checks": [{"name": "passing_check", "run": ["echo", "success"], "when_changed": ["**/*.py"]}]})
    )
    subprocess.run(["git", "add", ".curator/checks.json"], cwd=worktree, check=True)
    subprocess.run(["git", "commit", "-m", "add checks"], cwd=worktree, check=True)

    clock = Clock()
    store = Store(tmp_path / "curator.db")
    harness = FakeHarness(worktree=worktree)

    def launcher(entry, prompt, resume, state):
        from tests.test_curator_supervisor import ScriptedHandle

        def on_poll(polls):
            if polls < 2:
                return None
            # Create a real file change so the check matches when_changed pattern
            fix_file = Path(worktree) / "fix.py"
            fix_file.write_text("print('fixed')\n")
            subprocess.run(["git", "-C", worktree, "add", "fix.py"], capture_output=True, text=True, check=True)
            sha = subprocess.run(
                ["git", "-C", worktree, "commit", "-m", "Curator: fix"], capture_output=True, text=True, check=True
            )
            sha = subprocess.run(
                ["git", "-C", worktree, "rev-parse", "HEAD"], capture_output=True, text=True, check=True
            ).stdout.strip()
            # Write report to the path the supervisor expects: worktree/.curator-reports/{job_id}.json
            report_path = Path(worktree) / ".curator-reports" / f"{job_id}.json"
            report_path.parent.mkdir(parents=True, exist_ok=True)
            # write_worker_report expects a directory and creates report.json inside it,
            # but the supervisor expects the report directly at the file path.
            # Write directly to match worker_report_path.
            report = {
                "commit_sha": sha,
                "test_counts": {"pytest": 12},
                "checklist": [{"item": "fix", "status": "done"}],
                "background_processes": [],
                "files_changed": ["fix.py"],
                "remaining_issues": [],
                "ended_because": "complete",
            }
            report_path.write_text(json.dumps(report), encoding="utf-8")
            return 0

        return ScriptedHandle(on_poll)

    supervisor = Supervisor(
        store,
        harness,
        launcher,
        clock=clock,
        sleep=lambda s: clock.advance(s),
        config=SupervisorConfig(poll_s=1, stall_secs=300),
    )
    job_id = supervisor.create_job(worktree=worktree, brief_path=str(tmp_path / "brief.md"), kind="backend_agentic")
    (tmp_path / "brief.md").write_text("fix the parser\n")

    result = supervisor.run(
        job_id, type("S", (), {"ranked": [type("E", (), {"route": local_route_row("test-model")})()]})()
    )
    assert result["status"] == "awaiting_review"
    # Check that CHECK_PASSED event was emitted
    events = store.events(job_id)
    check_events = [e for e in events if e["type"] == "CHECK_PASSED"]
    assert len(check_events) == 1
    assert check_events[0]["payload"]["check"]["name"] == "passing_check"


def test_verify_completion_check_fails_verification(tmp_path, monkeypatch):
    from curator.store import Store
    from curator.supervisor import Supervisor, SupervisorConfig
    from tests.curator_fakes import local_route_row

    monkeypatch.chdir(tmp_path)
    worktree = init_worktree(tmp_path / "wt")

    # Create .curator/checks.json with a failing check
    checks_dir = Path(worktree) / ".curator"
    checks_dir.mkdir()
    checks_file = checks_dir / "checks.json"
    checks_file.write_text(
        json.dumps({"checks": [{"name": "failing_check", "run": ["false"], "when_changed": ["**/*.py"]}]})
    )
    subprocess.run(["git", "add", ".curator/checks.json"], cwd=worktree, check=True)
    subprocess.run(["git", "commit", "-m", "add checks"], cwd=worktree, check=True)

    clock = Clock()
    store = Store(tmp_path / "curator.db")
    harness = FakeHarness(worktree=worktree)

    def launcher(entry, prompt, resume, state):
        from tests.test_curator_supervisor import ScriptedHandle

        def on_poll(polls):
            if polls < 2:
                return None
            # Create a real file change so the check matches when_changed pattern
            fix_file = Path(worktree) / "fix.py"
            fix_file.write_text("print('fixed')\n")
            subprocess.run(["git", "-C", worktree, "add", "fix.py"], capture_output=True, text=True, check=True)
            sha = subprocess.run(
                ["git", "-C", worktree, "commit", "-m", "Curator: fix"], capture_output=True, text=True, check=True
            )
            sha = subprocess.run(
                ["git", "-C", worktree, "rev-parse", "HEAD"], capture_output=True, text=True, check=True
            ).stdout.strip()
            # Write report to the path the supervisor expects: worktree/.curator-reports/{job_id}.json
            report_path = Path(worktree) / ".curator-reports" / f"{job_id}.json"
            report_path.parent.mkdir(parents=True, exist_ok=True)
            # write_worker_report expects a directory and creates report.json inside it,
            # but the supervisor expects the report directly at the file path.
            # Write directly to match worker_report_path.
            report = {
                "commit_sha": sha,
                "test_counts": {"pytest": 12},
                "checklist": [{"item": "fix", "status": "done"}],
                "background_processes": [],
                "files_changed": ["fix.py"],
                "remaining_issues": [],
                "ended_because": "complete",
            }
            report_path.write_text(json.dumps(report), encoding="utf-8")
            return 0

        return ScriptedHandle(on_poll)

    supervisor = Supervisor(
        store,
        harness,
        launcher,
        clock=clock,
        sleep=lambda s: clock.advance(s),
        config=SupervisorConfig(poll_s=1, stall_secs=300),
    )
    job_id = supervisor.create_job(worktree=worktree, brief_path=str(tmp_path / "brief.md"), kind="backend_agentic")
    (tmp_path / "brief.md").write_text("fix the parser\n")

    result = supervisor.run(
        job_id, type("S", (), {"ranked": [type("E", (), {"route": local_route_row("test-model")})()]})()
    )
    # The check fails, so verification should fail and the job should be failed
    assert result["status"] == "failed"
    events = store.events(job_id)
    check_failed = [e for e in events if e["type"] == "CHECK_FAILED"]
    assert len(check_failed) == 1
    assert check_failed[0]["payload"]["check"]["name"] == "failing_check"
    verification_failed = [e for e in events if e["type"] == "VERIFICATION_FAILED"]
    assert len(verification_failed) == 1


def test_verify_completion_check_unavailable(tmp_path, monkeypatch):
    from curator.store import Store
    from curator.supervisor import Supervisor, SupervisorConfig
    from tests.curator_fakes import local_route_row

    monkeypatch.chdir(tmp_path)
    worktree = init_worktree(tmp_path / "wt")

    # Create .curator/checks.json with an unavailable check (command not found)
    checks_dir = Path(worktree) / ".curator"
    checks_dir.mkdir()
    checks_file = checks_dir / "checks.json"
    checks_file.write_text(
        json.dumps(
            {"checks": [{"name": "missing_tool", "run": ["/nonexistent/command_xyz"], "when_changed": ["**/*.py"]}]}
        )
    )
    subprocess.run(["git", "add", ".curator/checks.json"], cwd=worktree, check=True)
    subprocess.run(["git", "commit", "-m", "add checks"], cwd=worktree, check=True)

    clock = Clock()
    store = Store(tmp_path / "curator.db")
    harness = FakeHarness(worktree=worktree)

    def launcher(entry, prompt, resume, state):
        from tests.test_curator_supervisor import ScriptedHandle

        def on_poll(polls):
            if polls < 2:
                return None
            # Create a real file change so the check matches when_changed pattern
            fix_file = Path(worktree) / "fix.py"
            fix_file.write_text("print('fixed')\n")
            subprocess.run(["git", "-C", worktree, "add", "fix.py"], capture_output=True, text=True, check=True)
            sha = subprocess.run(
                ["git", "-C", worktree, "commit", "-m", "Curator: fix"], capture_output=True, text=True, check=True
            )
            sha = subprocess.run(
                ["git", "-C", worktree, "rev-parse", "HEAD"], capture_output=True, text=True, check=True
            ).stdout.strip()
            # Write report to the path the supervisor expects: worktree/.curator-reports/{job_id}.json
            report_path = Path(worktree) / ".curator-reports" / f"{job_id}.json"
            report_path.parent.mkdir(parents=True, exist_ok=True)
            # write_worker_report expects a directory and creates report.json inside it,
            # but the supervisor expects the report directly at the file path.
            # Write directly to match worker_report_path.
            report = {
                "commit_sha": sha,
                "test_counts": {"pytest": 12},
                "checklist": [{"item": "fix", "status": "done"}],
                "background_processes": [],
                "files_changed": ["fix.py"],
                "remaining_issues": [],
                "ended_because": "complete",
            }
            report_path.write_text(json.dumps(report), encoding="utf-8")
            return 0

        return ScriptedHandle(on_poll)

    supervisor = Supervisor(
        store,
        harness,
        launcher,
        clock=clock,
        sleep=lambda s: clock.advance(s),
        config=SupervisorConfig(poll_s=1, stall_secs=300),
    )
    job_id = supervisor.create_job(worktree=worktree, brief_path=str(tmp_path / "brief.md"), kind="backend_agentic")
    (tmp_path / "brief.md").write_text("fix the parser\n")

    result = supervisor.run(
        job_id, type("S", (), {"ranked": [type("E", (), {"route": local_route_row("test-model")})()]})()
    )
    # The check is unavailable, so it should NOT fail verification
    assert result["status"] == "awaiting_review"
    events = store.events(job_id)
    check_unavailable = [e for e in events if e["type"] == "CHECK_UNAVAILABLE"]
    assert len(check_unavailable) == 1
    assert check_unavailable[0]["payload"]["check"]["name"] == "missing_tool"
    # No VERIFICATION_FAILED for unavailable checks
    verification_failed = [e for e in events if e["type"] == "VERIFICATION_FAILED"]
    assert len(verification_failed) == 0


def test_check_results_stored_in_job(tmp_path, monkeypatch):
    from curator.store import Store
    from curator.supervisor import Supervisor, SupervisorConfig
    from tests.curator_fakes import local_route_row

    monkeypatch.chdir(tmp_path)
    worktree = init_worktree(tmp_path / "wt")

    checks_dir = Path(worktree) / ".curator"
    checks_dir.mkdir()
    checks_file = checks_dir / "checks.json"
    checks_file.write_text(
        json.dumps({"checks": [{"name": "stored_check", "run": ["echo", "ok"], "when_changed": ["**/*.py"]}]})
    )
    subprocess.run(["git", "add", ".curator/checks.json"], cwd=worktree, check=True)
    subprocess.run(["git", "commit", "-m", "add checks"], cwd=worktree, check=True)

    clock = Clock()
    store = Store(tmp_path / "curator.db")
    harness = FakeHarness(worktree=worktree)

    def launcher(entry, prompt, resume, state):
        from tests.test_curator_supervisor import ScriptedHandle

        def on_poll(polls):
            if polls < 2:
                return None
            # Create a real file change so the check matches when_changed pattern
            fix_file = Path(worktree) / "fix.py"
            fix_file.write_text("print('fixed')\n")
            subprocess.run(["git", "-C", worktree, "add", "fix.py"], capture_output=True, text=True, check=True)
            sha = subprocess.run(
                ["git", "-C", worktree, "commit", "-m", "Curator: fix"], capture_output=True, text=True, check=True
            )
            sha = subprocess.run(
                ["git", "-C", worktree, "rev-parse", "HEAD"], capture_output=True, text=True, check=True
            ).stdout.strip()
            # Write report to the path the supervisor expects: worktree/.curator-reports/{job_id}.json
            report_path = Path(worktree) / ".curator-reports" / f"{job_id}.json"
            report_path.parent.mkdir(parents=True, exist_ok=True)
            # write_worker_report expects a directory and creates report.json inside it,
            # but the supervisor expects the report directly at the file path.
            # Write directly to match worker_report_path.
            report = {
                "commit_sha": sha,
                "test_counts": {"pytest": 12},
                "checklist": [{"item": "fix", "status": "done"}],
                "background_processes": [],
                "files_changed": ["fix.py"],
                "remaining_issues": [],
                "ended_because": "complete",
            }
            report_path.write_text(json.dumps(report), encoding="utf-8")
            return 0

        return ScriptedHandle(on_poll)

    supervisor = Supervisor(
        store,
        harness,
        launcher,
        clock=clock,
        sleep=lambda s: clock.advance(s),
        config=SupervisorConfig(poll_s=1, stall_secs=300),
    )
    job_id = supervisor.create_job(worktree=worktree, brief_path=str(tmp_path / "brief.md"), kind="backend_agentic")
    (tmp_path / "brief.md").write_text("fix the parser\n")

    result = supervisor.run(
        job_id, type("S", (), {"ranked": [type("E", (), {"route": local_route_row("test-model")})()]})()
    )
    assert result["status"] == "awaiting_review"

    # Check that check_results_json is stored on the job row
    job = store.fetchone("SELECT check_results_json FROM jobs WHERE id=?", (job_id,))
    assert job is not None
    assert job["check_results_json"] is not None
    checks = json.loads(job["check_results_json"])
    assert len(checks) == 1
    assert checks[0]["name"] == "stored_check"
    assert checks[0]["passed"] is True


def test_watchdog_holds_off_while_a_project_check_runs(tmp_path, monkeypatch):
    import threading
    from typing import Any

    from curator.store import Store
    from curator.supervisor import Supervisor, SupervisorConfig, WorkerReport

    monkeypatch.chdir(tmp_path)
    # Limits far shorter than the check: without the hold-off the watchdog
    # would stop the job while its check is still running.
    monkeypatch.setenv("CURATOR_JOB_NO_PROGRESS_S", "1")
    monkeypatch.setenv("CURATOR_JOB_MAX_RUNTIME_S", "1")
    worktree = init_worktree(tmp_path / "wt")

    started = tmp_path / "check_started"
    release = tmp_path / "check_release"
    check_body = (
        "import os, time\n"
        f"open({str(started)!r}, 'w').close()\n"
        "for _ in range(300):\n"
        f"    if os.path.exists({str(release)!r}):\n"
        "        break\n"
        "    time.sleep(0.1)\n"
    )
    checks_dir = Path(worktree) / ".curator"
    checks_dir.mkdir()
    (checks_dir / "checks.json").write_text(
        json.dumps(
            {"checks": [{"name": "slow_check", "run": ["python3", "-c", check_body], "when_changed": ["**/*.py"]}]}
        )
    )
    subprocess.run(["git", "add", ".curator/checks.json"], cwd=worktree, check=True)
    subprocess.run(["git", "commit", "-m", "add checks"], cwd=worktree, check=True)
    base_sha = subprocess.run(
        ["git", "-C", worktree, "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()

    clock = Clock()
    store = Store(tmp_path / "curator.db")
    supervisor = Supervisor(
        store,
        FakeHarness(worktree=worktree),
        lambda *a, **kw: None,
        clock=clock,
        sleep=lambda s: clock.advance(s),
        config=SupervisorConfig(poll_s=1, stall_secs=300),
    )
    job_id = supervisor.create_job(worktree=worktree, brief_path=str(tmp_path / "brief.md"), kind="backend_agentic")
    (tmp_path / "brief.md").write_text("fix the parser\n")

    # A worker commit so the check matches its when_changed pattern.
    fix_file = Path(worktree) / "fix.py"
    fix_file.write_text("print('fixed')\n")
    subprocess.run(["git", "-C", worktree, "add", "fix.py"], capture_output=True, check=True)
    subprocess.run(["git", "-C", worktree, "commit", "-m", "Curator: fix"], capture_output=True, check=True)
    sha = subprocess.run(
        ["git", "-C", worktree, "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    report = WorkerReport(
        commit_sha=sha,
        test_counts={"pytest": 3},
        checklist=[{"item": "fix", "status": "done"}],
        files_changed=["fix.py"],
        ended_because="complete",
    )

    # The job looks like a long-running, quiet job: exactly what the
    # watchdog is built to escalate. base_sha is what an attempt start
    # records in the real flow.
    store.execute(
        "UPDATE jobs SET state='running', base_sha=?,"
        " updated_at='2000-01-01T00:00:00+00:00',"
        " created_at='2000-01-01T00:00:00+00:00' WHERE id=?",
        (base_sha, job_id),
    )
    job: dict[str, Any] = dict(store.fetchone("SELECT * FROM jobs WHERE id=?", (job_id,)) or {})
    outcome: dict[str, Any] = {}

    def run_verify() -> None:
        ok, reasons = supervisor.verify_completion(job, report, "", "")
        outcome["ok"] = ok
        outcome["reasons"] = reasons

    worker = threading.Thread(target=run_verify)
    worker.start()
    # Wait until the check has really started inside verify_completion.
    for _ in range(100):
        if started.exists():
            break
        time.sleep(0.1)
    assert started.exists(), "check never started"

    # The check runs (it started) and lasts longer than the limits: the
    # watchdog must hold off and leave the job alone.
    actions = supervisor.watchdog_tick()
    assert actions == []
    row = store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
    assert row is not None and row["state"] == "running"
    assert "JOB_WATCHDOG" not in [e["type"] for e in store.events(job_id)]
    assert "JOB_NEEDS_HUMAN" not in [e["type"] for e in store.events(job_id)]

    # Release the check; verification must complete as a pass.
    release.write_text("go")
    worker.join(timeout=60)
    assert not worker.is_alive()
    assert outcome.get("ok") is True, outcome.get("reasons")
    events = [e["type"] for e in store.events(job_id)]
    assert "CHECK_PASSED" in events
    stored = store.fetchone("SELECT check_results_json FROM jobs WHERE id=?", (job_id,))
    assert stored is not None and stored["check_results_json"] is not None
    assert json.loads(stored["check_results_json"])[0]["name"] == "slow_check"


def test_detect_test_failure_in_report_lines_reach_reasons_and_prompt(tmp_path, monkeypatch):
    from curator.reviewer import build_review_prompt, collect_review_context
    from curator.store import Store
    from curator.supervisor import Supervisor, SupervisorConfig, WorkerReport

    monkeypatch.chdir(tmp_path)
    worktree = init_worktree(tmp_path / "wt")
    base_sha = subprocess.run(
        ["git", "-C", worktree, "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()

    clock = Clock()
    store = Store(tmp_path / "curator.db")
    supervisor = Supervisor(
        store,
        FakeHarness(worktree=worktree),
        lambda *a, **kw: None,
        clock=clock,
        sleep=lambda s: clock.advance(s),
        config=SupervisorConfig(poll_s=1, stall_secs=300),
    )
    job_id = supervisor.create_job(worktree=worktree, brief_path=str(tmp_path / "brief.md"), kind="backend_agentic")
    (tmp_path / "brief.md").write_text("fix the parser\n")

    fix_file = Path(worktree) / "fix.py"
    fix_file.write_text("print('fixed')\n")
    subprocess.run(["git", "-C", worktree, "add", "fix.py"], capture_output=True, check=True)
    subprocess.run(["git", "-C", worktree, "commit", "-m", "Curator: fix"], capture_output=True, check=True)
    sha = subprocess.run(
        ["git", "-C", worktree, "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()

    # A report that says tests failed: the flag lines must reach the
    # verification reasons (and so the needs_human reason) and the prompt.
    report_data = {
        "commit_sha": sha,
        "test_counts": {"pytest": 12},
        "checklist": [{"item": "fix", "status": "done"}],
        "background_processes": [],
        "files_changed": ["fix.py"],
        "remaining_issues": ["playwright layout spec failed: 0 passed"],
        "ended_because": "complete",
    }
    # The report file lives outside the worktree: a report written inside
    # the worktree would make the tree dirty and stop verification early.
    report_path = tmp_path / "reports" / f"{job_id}.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report_data), encoding="utf-8")

    store.execute(
        "UPDATE jobs SET state='running', base_sha=? WHERE id=?",
        (base_sha, job_id),
    )
    job = dict(store.fetchone("SELECT * FROM jobs WHERE id=?", (job_id,)) or {})
    report = WorkerReport.load(report_path)
    assert report is not None

    # 1) verify_completion reasons carry the flag line (this is what the
    #    circuit breaker puts into the needs_human text).
    ok, reasons = supervisor.verify_completion(job, report, "", "")
    assert ok is False
    assert any("playwright layout spec failed" in reason for reason in reasons), reasons

    # 2) The same report, read as a dict by the reviewer, lands in the prompt.
    ctx = collect_review_context(worktree, base_sha, str(tmp_path / "brief.md"), str(report_path), commit_sha=sha)
    assert any("playwright layout spec failed" in flag for flag in ctx["test_failure_flags"]), ctx["test_failure_flags"]
    prompt = build_review_prompt(ctx)
    assert "Test-failure signals" in prompt
    assert "playwright layout spec failed" in prompt


def test_review_lock_acquire_release():
    from curator.store import Store
    from curator.supervisor import Supervisor, SupervisorConfig
    from tests.curator_fakes import Clock, init_worktree

    with tempfile.TemporaryDirectory() as tmpdir:
        store = Store(Path(tmpdir) / "curator.db")
        harness = FakeHarness(worktree="")  # worktree not needed for these tests
        clock = Clock()
        supervisor = Supervisor(
            store,
            harness,
            lambda *a, **kw: None,
            clock=clock,
            sleep=lambda s: clock.advance(s),
            config=SupervisorConfig(),
        )
        job_id = supervisor.create_job(
            worktree=init_worktree(Path(tmpdir) / "wt"),
            brief_path=str(Path(tmpdir) / "brief.md"),
            kind="backend_agentic",
        )

        # Acquire lock
        assert store.acquire_review_lock(job_id, "owner1") is True
        locked, owner = store.is_review_locked(job_id)
        assert locked is True
        assert owner == "owner1"

        # Second acquire should fail
        assert store.acquire_review_lock(job_id, "owner2") is False
        locked, owner = store.is_review_locked(job_id)
        assert locked is True
        assert owner == "owner1"

        # Release by owner1
        assert store.release_review_lock(job_id, "owner1") is True
        locked, owner = store.is_review_locked(job_id)
        assert locked is False
        assert owner is None

        # Now owner2 can acquire
        assert store.acquire_review_lock(job_id, "owner2") is True
        locked, owner = store.is_review_locked(job_id)
        assert locked is True
        assert owner == "owner2"


def test_review_lock_expired():
    import time

    from curator.store import Store
    from curator.supervisor import Supervisor, SupervisorConfig
    from tests.curator_fakes import Clock, init_worktree

    with tempfile.TemporaryDirectory() as tmpdir:
        store = Store(Path(tmpdir) / "curator.db")
        harness = FakeHarness(worktree="")
        clock = Clock()
        supervisor = Supervisor(
            store,
            harness,
            lambda *a, **kw: None,
            clock=clock,
            sleep=lambda s: clock.advance(s),
            config=SupervisorConfig(),
        )
        job_id = supervisor.create_job(
            worktree=init_worktree(Path(tmpdir) / "wt"),
            brief_path=str(Path(tmpdir) / "brief.md"),
            kind="backend_agentic",
        )

        # Acquire lock with short TTL
        assert store.acquire_review_lock(job_id, "owner1", ttl_s=1) is True
        time.sleep(1.1)  # Wait for expiry

        # Lock should be expired
        locked, owner = store.is_review_locked(job_id)
        assert locked is False
        assert owner is None

        # New owner can acquire
        assert store.acquire_review_lock(job_id, "owner2") is True


# ---------------------------------------------------------- integration: review flow with checks


def test_get_job_shows_checks_and_reviewer_prompt_includes_them(tmp_path, monkeypatch):
    """Integration test: GET /api/jobs/{id} shows checks, and reviewer prompt includes them."""
    from fastapi.testclient import TestClient

    from curator.api import CuratorAPI
    from curator.server import create_app
    from curator.store import Store

    # Create a temporary database
    db_path = tmp_path / "test.db"
    store = Store(db_path)

    # Create a fake harness that does nothing
    class FakeHarness:
        def close(self):
            pass

    # Disable token for testing
    monkeypatch.setenv("CURATOR_TOKEN", "")

    # Create the API with a real store but fake harness
    api = CuratorAPI(
        store,
        harness=FakeHarness(),
        harnesses={},
        probe_executor=None,
        opencode_config_dir=None,
    )
    # Disable auto AI review for tests
    api.server_reviews_jobs = False

    # Create brief directory
    brief_dir = tmp_path / "briefs"
    brief_dir.mkdir()

    # A sent-back job is started again by a background thread. Here that run does
    # nothing, so the job stays queued and its state does not depend on timing.
    app = create_app(api=api, store=store, job_runner=lambda *_args: None, brief_dir=brief_dir)
    client = TestClient(app)

    # Create a job with check_results_json populated
    from curator.store import utc_now_iso

    job_id = "integration_test_job"
    stamp = utc_now_iso()
    check_results = [
        {
            "name": "unit tests",
            "passed": True,
            "seconds": 12.34,
            "last_lines": ["all passed"],
            "screenshots": [],
            "error": None,
        },
        {
            "name": "lint",
            "passed": False,
            "seconds": 5.67,
            "last_lines": ["error: unused variable"],
            "screenshots": [],
            "error": None,
        },
    ]
    store.execute(
        "INSERT INTO jobs (id, state, base_sha, worktree, privacy, brief_path, created_at, updated_at, check_results_json)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (job_id, "awaiting_review", "abc123", "/tmp/wt", "private", "", stamp, stamp, json.dumps(check_results)),
    )

    # Test 1: GET /api/jobs/{job_id} shows checks
    response = client.get(f"/api/jobs/{job_id}")
    assert response.status_code == 200
    data = response.json()
    assert "checks" in data
    assert len(data["checks"]) == 2
    assert data["checks"][0]["name"] == "unit tests"
    assert data["checks"][0]["passed"] is True
    assert data["checks"][1]["name"] == "lint"
    assert data["checks"][1]["passed"] is False

    # Test 2: Verify the reviewer prompt includes check results
    from curator.reviewer import build_review_prompt, collect_review_context

    # Collect context with checks
    ctx = collect_review_context(
        "/tmp/wt",
        "abc123",
        "brief.md",
        None,
        commit_sha="def456",
        checks=check_results,
    )
    assert "checks" in ctx
    assert len(ctx["checks"]) == 2

    # Build prompt and verify it includes the checks block
    prompt = build_review_prompt(ctx)
    assert "## Project checks" in prompt
    assert "**unit tests**" in prompt
    assert "**lint**" in prompt


# ------------------------------------------- integration: the real ai_review_job door


def _ai_review_setup(tmp_path):
    """A store + git worktree + awaiting_review job, with helpers ready to go."""
    from tests.test_curator_reviewer import add_job, make_store

    store = make_store(tmp_path)
    wt = init_worktree(tmp_path / "wt")
    base = git_head(wt)
    commit_file(wt, "feature.txt", "feature\n", "add feature")
    job_id = add_job(store, state="awaiting_review", base_sha=base, worktree=wt)
    store.append_event(job_id, "ATTEMPT_STARTED", {"route_id": "test-route"})
    return store, wt, job_id


def _rank_one_reviewer(monkeypatch):
    import curator.api as api_mod
    from curator.reviewer import MAX_REVIEWER_ATTEMPTS
    from tests.test_curator_reviewer import FakeRoute

    monkeypatch.setattr(
        api_mod,
        "rank_reviewer_routes",
        lambda curator, job, *, limit=MAX_REVIEWER_ATTEMPTS: [FakeRoute("reviewer-x--q4_k_m", rating=8.0)],
    )


def test_ai_review_job_passes_checks_from_job_row_to_reviewer_prompt(tmp_path, monkeypatch):
    """The real ai_review_job door carries check_results_json into the prompt.

    Runs ai_review_job with a mocked probe (no review_executor) and asserts the
    prompt handed to the reviewer contains the project checks. Also proves the
    store review lock is held while the review runs and released afterwards.
    """
    from curator.api import CuratorAPI

    store, wt, job_id = _ai_review_setup(tmp_path)
    check_results = [
        {"name": "unit tests", "passed": True, "seconds": 1.5, "last_lines": ["ok"], "screenshots": [], "error": None},
        {
            "name": "browser smoke",
            "passed": False,
            "seconds": 2.5,
            "last_lines": ["timeout"],
            "screenshots": [],
            "error": None,
        },
    ]
    store.execute("UPDATE jobs SET check_results_json=? WHERE id=?", (json.dumps(check_results), job_id))
    _rank_one_reviewer(monkeypatch)

    prompts: list[str] = []
    lock_during_review: list[bool] = []

    def factory(harness, cwd):
        def probe(native_id, prompt, timeout, _cwd):
            prompts.append(prompt)
            locked, _owner = store.is_review_locked(job_id)
            lock_during_review.append(locked)

            class Result:
                stdout = '{"verdict": "approved", "summary": "ok", "issues": []}'

            return Result()

        return probe

    monkeypatch.setattr("curator.probes.harness_executor", factory)

    api = CuratorAPI(store, harness=FakeHarness(worktree=wt))
    # No review_executor: the real probe path runs so checks reach the prompt.
    assert api.review_executor is None
    result = api.ai_review_job(job_id)

    assert result["status"] == "approved"
    assert len(prompts) == 1
    prompt = prompts[0]
    assert "## Project checks" in prompt
    assert "**unit tests**" in prompt
    assert "**browser smoke**" in prompt
    # The review lock is held while the reviewer runs, then released.
    assert lock_during_review == [True]
    locked, owner = store.is_review_locked(job_id)
    assert locked is False
    assert owner is None


def test_ai_review_job_returns_review_locked_when_lock_held(tmp_path, monkeypatch):
    """A second review of the same job is refused while the store lock is held."""
    from curator.api import CuratorAPI

    store, wt, job_id = _ai_review_setup(tmp_path)
    _rank_one_reviewer(monkeypatch)

    # Another reviewer holds the lock.
    assert store.acquire_review_lock(job_id, "other-reviewer") is True

    api = CuratorAPI(store, harness=FakeHarness(worktree=wt))
    result = api.ai_review_job(job_id)

    assert result["status"] == "review_locked"
    # The holder's lock is untouched and a review-skipped event was recorded.
    locked, owner = store.is_review_locked(job_id)
    assert locked is True
    assert owner == "other-reviewer"
    events = [e["type"] for e in store.events(job_id)]
    assert "AI_REVIEW_SKIPPED" in events


def test_ai_review_job_releases_lock_when_reviewer_fails(tmp_path, monkeypatch):
    """The lock is released in the finally block even when the review fails."""
    from curator.api import CuratorAPI

    store, wt, job_id = _ai_review_setup(tmp_path)
    _rank_one_reviewer(monkeypatch)

    def factory(harness, cwd):
        def probe(native_id, prompt, timeout, _cwd):
            raise RuntimeError("reviewer exploded")

        return probe

    monkeypatch.setattr("curator.probes.harness_executor", factory)

    api = CuratorAPI(store, harness=FakeHarness(worktree=wt))
    result = api.ai_review_job(job_id)

    assert result["status"] == "reviewer_failed"
    # The finally block released the lock despite the failure.
    locked, owner = store.is_review_locked(job_id)
    assert locked is False
    assert owner is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def test_a_check_gets_spec_paths_as_seen_from_its_own_folder(tmp_path):
    (tmp_path / "ui").mkdir()
    check = CheckSpec.from_dict(
        {"name": "ui", "run": ["echo", "{changed_specs}"], "changed_specs": "ui/e2e/*.spec.ts", "cwd": "ui"}
    )
    result = run_check(check, ["ui/e2e/a.spec.ts"], str(tmp_path))
    assert result.passed is True
    assert result.last_lines == ["e2e/a.spec.ts"]


def test_a_check_never_runs_in_a_folder_outside_the_job(tmp_path):
    (tmp_path / "job").mkdir()
    check = CheckSpec.from_dict({"name": "out", "run": ["touch", "written"], "cwd": ".."})
    result = run_check(check, [], str(tmp_path / "job"))
    assert result.passed is None
    assert "outside the job" in (result.error or "")
    assert not (tmp_path / "written").exists()


def test_a_check_can_import_packages_from_worktree_venv_site_packages(tmp_path):
    """A job that installs test deps (like flask) in its worktree .venv passes checks under trusted python3."""
    import sys

    job = tmp_path / "job"
    sp = job / ".venv" / "lib" / "python3.13" / "site-packages"
    sp.mkdir(parents=True)
    (job / ".venv" / "pyvenv.cfg").write_text("home = /usr/local/bin\n", encoding="utf-8")
    (sp / "worktree_only_dep.py").write_text("VALUE = 'from-venv'\n", encoding="utf-8")
    check = CheckSpec.from_dict(
        {"name": "import-venv-dep", "run": [sys.executable, "-c", "import worktree_only_dep; print(worktree_only_dep.VALUE)"]}
    )
    result = run_check(check, [], str(job))
    assert result.passed is True
    assert result.last_lines == ["from-venv"]
