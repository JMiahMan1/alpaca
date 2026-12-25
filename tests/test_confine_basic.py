"""Real-start tests for curator/confine.py (no mocks).

These tests run the confine module as a subprocess and assert observable side
effects.  Landlock is available in this container (ABI 11), so confinement
tests assert real EACCES/permission-denied outcomes.
"""
from __future__ import annotations

import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run(
    cwd: Path,
    argv: list[str],
    *,
    env_extra: dict[str, str] | None = None,
    input_text: str | None = None,
    timeout: int = 30,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    # Keep TMPDIR inside cwd by default so tests do not depend on host /tmp rules.
    env.setdefault("TMPDIR", str(cwd))
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [sys.executable, "-I", str(REPO_ROOT / "curator" / "confine.py"), *argv],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        input=input_text,
        env=env,
        timeout=timeout,
    )


def _make_job(root: Path, name: str) -> Path:
    job = root / name
    job.mkdir(parents=True, exist_ok=True)
    (job / ".alpaca-router").mkdir(exist_ok=True)
    return job


@pytest.fixture()
def outside_root(tmp_path: Path) -> Path:
    """Scratch directory outside /tmp for denied-write targets.

    /tmp is writable by design, so a target under pytest's tmp_path
    (which lives in /tmp) would wrongly succeed.  Denied-write targets
    go here instead; the directory is removed after the test.
    """
    d = Path.home() / ".cache" / "alpaca-confine-tests" / tmp_path.name
    d.mkdir(parents=True, exist_ok=True)
    yield d
    shutil.rmtree(d, ignore_errors=True)


def _write_probe(path: Path) -> list[str]:
    # Use python to attempt the write so we get a clear exit code.
    code = "open(" + repr(str(path)) + ", 'w').write('x')"
    return ["-c", shlex.quote(sys.executable) + " -c " + shlex.quote(code)]


def _rm_probe(path: Path) -> list[str]:
    code = "import os; os.remove(" + repr(str(path)) + ")"
    return ["-c", shlex.quote(sys.executable) + " -c " + shlex.quote(code)]


def test_check_reports_unconfined_without_marker(tmp_path: Path) -> None:
    result = _run(tmp_path, ["--check"], env_extra={"CURATOR_WORKTREE_ROOTS": str(tmp_path)})
    assert result.returncode == 0
    out = result.stdout.lower()
    assert "not confined" in out
    assert "no .alpaca-router marker" in out.lower() or "marker" in out


def test_check_reports_confined_with_marker(tmp_path: Path) -> None:
    job = _make_job(tmp_path, "job")
    result = _run(job, ["--check"], env_extra={"CURATOR_WORKTREE_ROOTS": str(tmp_path)})
    assert result.returncode == 0
    out = result.stdout.lower()
    assert "confined" in out
    assert str(job) in result.stdout
    assert "writable" in out


def test_own_folder_writable(tmp_path: Path) -> None:
    job = _make_job(tmp_path, "job")
    target = job / "ok.txt"
    result = _run(job, _write_probe(target), env_extra={"CURATOR_WORKTREE_ROOTS": str(tmp_path)})
    assert result.returncode == 0, result.stderr
    assert target.read_text() == "x"


def test_other_worktree_write_denied(tmp_path: Path, outside_root: Path) -> None:
    job = _make_job(tmp_path, "job-a")
    other = _make_job(outside_root, "job-b")
    target = other / "should-not-exist.txt"
    result = _run(job, _write_probe(target), env_extra={"CURATOR_WORKTREE_ROOTS": str(tmp_path)})
    assert result.returncode != 0
    assert not target.exists()
    err = (result.stderr + result.stdout).lower()
    assert "permission" in err or "denied" in err or "read-only" in err


def test_symlink_escape_write_denied(tmp_path: Path, outside_root: Path) -> None:
    job = _make_job(tmp_path, "job")
    outside = outside_root / "outside"
    outside.mkdir()
    secret = outside / "secret.txt"
    secret.write_text("original")
    link = job / "escape"
    link.symlink_to(outside)
    result = _run(job, _write_probe(link / "pwned.txt"), env_extra={"CURATOR_WORKTREE_ROOTS": str(tmp_path)})
    assert result.returncode != 0
    assert not (outside / "pwned.txt").exists()
    assert secret.read_text() == "original"


def test_app_like_source_write_denied(tmp_path: Path, outside_root: Path) -> None:
    # Simulate /app-like source tree outside the job root.
    app = outside_root / "app"
    (app / "curator").mkdir(parents=True)
    target = app / "curator" / "owned.py"
    target.write_text("original")
    job = _make_job(tmp_path / "worktrees", "job")
    result = _run(
        job,
        _write_probe(target),
        env_extra={"CURATOR_WORKTREE_ROOTS": str(tmp_path / "worktrees")},
    )
    assert result.returncode != 0
    assert target.read_text() == "original"


def test_site_packages_write_denied(tmp_path: Path, outside_root: Path) -> None:
    # Create a fake site-packages outside the job.
    site = outside_root / "site-packages"
    site.mkdir()
    target = site / "pkg.py"
    target.write_text("original")
    job = _make_job(tmp_path / "worktrees", "job")
    result = _run(
        job,
        _write_probe(target),
        env_extra={"CURATOR_WORKTREE_ROOTS": str(tmp_path / "worktrees")},
    )
    assert result.returncode != 0
    assert target.read_text() == "original"


def test_rm_other_job_file_denied(tmp_path: Path, outside_root: Path) -> None:
    job = _make_job(tmp_path, "job-a")
    other = _make_job(outside_root, "job-b")
    victim = other / "victim.txt"
    victim.write_text("keep me")
    result = _run(job, _rm_probe(victim), env_extra={"CURATOR_WORKTREE_ROOTS": str(tmp_path)})
    assert result.returncode != 0
    assert victim.exists()
    assert victim.read_text() == "keep me"


def test_git_commit_in_own_folder(tmp_path: Path) -> None:
    job = _make_job(tmp_path, "job")
    env = {"CURATOR_WORKTREE_ROOTS": str(tmp_path)}
    # init repo
    r = subprocess.run(["git", "init"], cwd=job, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=job, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=job, check=True, capture_output=True)
    (job / "f.txt").write_text("hello\n")
    r = _run(job, ["-c", "git add f.txt && git commit -m 'init'"], env_extra=env)
    assert r.returncode == 0, r.stderr + r.stdout
    log = subprocess.run(["git", "log", "--oneline"], cwd=job, capture_output=True, text=True)
    assert "init" in log.stdout


def test_git_branch_in_own_folder(tmp_path: Path) -> None:
    job = _make_job(tmp_path, "job")
    env = {"CURATOR_WORKTREE_ROOTS": str(tmp_path)}
    subprocess.run(["git", "init"], cwd=job, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=job, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=job, check=True, capture_output=True)
    (job / "f.txt").write_text("hello\n")
    subprocess.run(["git", "add", "f.txt"], cwd=job, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=job, check=True, capture_output=True)
    r = _run(job, ["-c", "git branch feature && git branch --list"], env_extra=env)
    assert r.returncode == 0, r.stderr + r.stdout
    assert "feature" in r.stdout

def test_git_fetch_in_own_folder(tmp_path: Path) -> None:
    # local bare "remote"
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "--bare", str(remote)], check=True, capture_output=True)
    seed = tmp_path / "seed"
    seed.mkdir()
    subprocess.run(["git", "init"], cwd=seed, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=seed, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=seed, check=True, capture_output=True)
    (seed / "f.txt").write_text("hello\n")
    subprocess.run(["git", "add", "f.txt"], cwd=seed, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=seed, check=True, capture_output=True)
    subprocess.run(["git", "remote", "add", "origin", str(remote)], cwd=seed, check=True, capture_output=True)
    subprocess.run(["git", "push", "-u", "origin", "HEAD"], cwd=seed, check=True, capture_output=True)

    job = tmp_path / "job"
    subprocess.run(["git", "clone", str(remote), str(job)], check=True, capture_output=True)
    (job / ".alpaca-router").mkdir(exist_ok=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=job, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=job, check=True, capture_output=True)
    env = {"CURATOR_WORKTREE_ROOTS": str(tmp_path)}
    r = _run(job, ["-c", "git fetch origin"], env_extra=env)
    assert r.returncode == 0, r.stderr + r.stdout



def test_pytest_runs_in_own_folder(tmp_path: Path) -> None:
    job = _make_job(tmp_path, "job")
    (job / "test_ok.py").write_text("def test_ok():\n    assert True\n")
    result = _run(
        job,
        ["-c", f"{shlex.quote(sys.executable)} -m pytest -q test_ok.py"],
        env_extra={"CURATOR_WORKTREE_ROOTS": str(tmp_path)},
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "1 passed" in result.stdout


def test_node_program_in_own_folder(tmp_path: Path) -> None:
    job = _make_job(tmp_path, "job")
    (job / "hello.js").write_text("console.log('node-ok')\n")
    result = _run(job, ["-c", "node hello.js"], env_extra={"CURATOR_WORKTREE_ROOTS": str(tmp_path)})
    assert result.returncode == 0, result.stderr
    assert "node-ok" in result.stdout


def test_argument_quoting_preserved(tmp_path: Path) -> None:
    job = _make_job(tmp_path, "job")
    # The command must see the quoted argument as a single arg with spaces.
    result = _run(
        job,
        ["-c", "python3 -c \"import sys; print(sys.argv[1])\" 'a b  c'"],
        env_extra={"CURATOR_WORKTREE_ROOTS": str(tmp_path)},
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "a b  c"


def test_exit_code_passed_through(tmp_path: Path) -> None:
    job = _make_job(tmp_path, "job")
    result = _run(job, ["-c", "exit 42"], env_extra={"CURATOR_WORKTREE_ROOTS": str(tmp_path)})
    assert result.returncode == 42


def test_stdin_passed_through(tmp_path: Path) -> None:
    job = _make_job(tmp_path, "job")
    result = _run(
        job,
        ["-c", "cat"],
        env_extra={"CURATOR_WORKTREE_ROOTS": str(tmp_path)},
        input_text="hello-stdin",
    )
    assert result.returncode == 0, result.stderr
    assert "hello-stdin" in result.stdout


def test_signal_exit_code_passed_through(tmp_path: Path) -> None:
    job = _make_job(tmp_path, "job")
    # Kill self with SIGTERM; bash reports 143 (128+15) or -15.
    result = _run(job, ["-c", "kill -TERM $$"], env_extra={"CURATOR_WORKTREE_ROOTS": str(tmp_path)})
    assert result.returncode in (143, -signal.SIGTERM)


def test_two_jobs_concurrent(tmp_path: Path, outside_root: Path) -> None:
    job_a = _make_job(tmp_path, "job-a")
    job_b = _make_job(tmp_path, "job-b")
    other = outside_root / "outside.txt"
    other.write_text("keep")
    env = {"CURATOR_WORKTREE_ROOTS": str(tmp_path)}

    script = (
        "import os,sys,time,pathlib;"
        "p=pathlib.Path(sys.argv[1]);"
        "p.write_text('ok');"
        "time.sleep(0.2);"
        "print(p.read_text())"
    )
    pa = subprocess.Popen(
        [sys.executable, "-I", str(REPO_ROOT / "curator" / "confine.py"), "-c", f"{shlex.quote(sys.executable)} -c {shlex.quote(script)} own.txt"],
        cwd=str(job_a),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT), **env},
    )
    pb = subprocess.Popen(
        [sys.executable, "-I", str(REPO_ROOT / "curator" / "confine.py"), "-c", f"{shlex.quote(sys.executable)} -c {shlex.quote(script)} own.txt"],
        cwd=str(job_b),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT), **env},
    )
    _out_a, err_a = pa.communicate(timeout=30)
    _out_b, err_b = pb.communicate(timeout=30)
    assert pa.returncode == 0, err_a
    assert pb.returncode == 0, err_b
    assert (job_a / "own.txt").read_text() == "ok"
    assert (job_b / "own.txt").read_text() == "ok"
    # neither job could touch outside
    ra = _run(job_a, _write_probe(other), env_extra=env)
    rb = _run(job_b, _write_probe(other), env_extra=env)
    assert ra.returncode != 0
    assert rb.returncode != 0
    assert other.read_text() == "keep"


def test_working_folder_outside_every_root_no_marker_runs_unconfined(tmp_path: Path) -> None:
    # No marker, and cwd is outside configured roots: this is not a job folder.
    # The wrapper must run the command unconfined (non-job commands must work).
    outside = tmp_path / "plain"
    outside.mkdir()
    roots = tmp_path / "roots"
    roots.mkdir()
    target = outside / "ok.txt"
    result = _run(
        outside,
        ["-c", f"echo hello > {shlex.quote(str(target))}"],
        env_extra={"CURATOR_WORKTREE_ROOTS": str(roots)},
    )
    assert result.returncode == 0, result.stderr
    assert target.read_text().strip() == "hello"


def test_marked_folder_outside_configured_roots_is_still_confined(tmp_path: Path, outside_root: Path) -> None:
    # A marker-bearing folder is a job signal; failing open would be unsafe.
    roots = tmp_path / "roots"
    roots.mkdir()
    job = outside_root / "rogue-job"
    job.mkdir()
    (job / ".alpaca-router").mkdir()
    outside = outside_root / "outside.txt"
    outside.write_text("keep")
    result = _run(
        job,
        _write_probe(outside),
        env_extra={"CURATOR_WORKTREE_ROOTS": str(roots)},
    )
    assert result.returncode != 0
    assert outside.read_text() == "keep"


def test_subprocess_runner_does_not_route_through_confine(tmp_path: Path, outside_root: Path, monkeypatch) -> None:
    """subprocess_runner starts the agent program itself (OpenCode, PI).

    A confined agent could not save its session under ~/.local/share/opencode
    or ~/.pi, so subprocess_runner must run commands directly even when the
    confine wrapper is configured.  Only the agent's own shell commands are
    confined, through SHELL.
    """
    from curator.harness import subprocess_runner
    from curator.opencode_setup import install_confine_shell

    wrapper = install_confine_shell(tmp_path / "bin" / "curator-confine")
    monkeypatch.setenv("CURATOR_CONFINE_SHELL", str(wrapper))
    monkeypatch.setenv("CURATOR_WORKTREE_ROOTS", str(tmp_path))

    job = _make_job(tmp_path, "job")
    outside = outside_root / "outside.txt"

    # The command runs directly: a write outside the job folder succeeds
    # (through the wrapper it would be denied), and the argv the child saw
    # is exactly what was passed (no wrapper prefix, no shlex re-join).
    script = (
        "import json,sys;"
        "open(sys.argv[1], 'w').write('ok');"
        "print(json.dumps(sys.argv[1:]))"
    )
    result = subprocess_runner(
        [sys.executable, "-c", script, str(outside), "two words"],
        cwd=str(job),
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert outside.read_text() == "ok"
    import json as _json

    assert _json.loads(result.stdout.strip()) == [str(outside), "two words"]


def test_opencode_prepare_installs_wrapper_and_denies_external_directory(tmp_path: Path, monkeypatch) -> None:
    """End-to-end: prepare() installs the confine wrapper and writes deny permission."""
    from curator.opencode_setup import prepare

    host_config = tmp_path / "host-config"
    host_config.mkdir()
    (host_config / "opencode.jsonc").write_text('{"permission": {"external_directory": {"*": "ask"}}}\n')
    home = tmp_path / "home"
    wrapper = tmp_path / "bin" / "curator-confine"
    monkeypatch.setenv("CURATOR_CONFINE_SHELL", str(wrapper))

    prepare(home, host_config=host_config, host_auth=tmp_path / "none.json", zen_key="k")

    assert wrapper.is_file()
    assert os.access(wrapper, os.X_OK)
    text = wrapper.read_text()
    assert "confine.py" in text

    config = json.loads((home / ".config" / "opencode" / "opencode.jsonc").read_text())
    ext = config["permission"]["external_directory"]
    # The last rule that fits wins: "*" at the end refused the job its own brief.
    assert next(iter(ext.items())) == ("*", "deny")
    assert ext["/tmp/**"] == "allow"
    assert any(folder.endswith("/briefs/**") for folder in ext)


def test_worktree_under_root_without_marker_is_confined(tmp_path: Path, outside_root: Path) -> None:
    """Placement under a configured root identifies the job folder; no marker needed."""
    roots = tmp_path / "roots"
    job = roots / "job-placement"
    job.mkdir(parents=True)
    # No .alpaca-router marker anywhere: detection must use placement.
    ok_target = job / "inside.txt"
    r = _run(
        job,
        _write_probe(ok_target),
        env_extra={"CURATOR_WORKTREE_ROOTS": str(roots)},
    )
    assert r.returncode == 0, r.stderr
    assert ok_target.read_text() == "x"
    # Writing outside the root is denied.
    outside = outside_root / "outside.txt"
    outside.write_text("keep")
    r = _run(
        job,
        _write_probe(outside),
        env_extra={"CURATOR_WORKTREE_ROOTS": str(roots)},
    )
    assert r.returncode != 0
    assert outside.read_text() == "keep"


def test_worktree_subdirectory_confines_to_root_child(tmp_path: Path, outside_root: Path) -> None:
    """A command in a subdirectory of the worktree confines to the worktree root."""
    roots = tmp_path / "roots"
    job = roots / "job-deep"
    sub = job / "src" / "nested"
    sub.mkdir(parents=True)
    ok_target = job / "inside.txt"
    r = _run(
        sub,
        _write_probe(ok_target),
        env_extra={"CURATOR_WORKTREE_ROOTS": str(roots)},
    )
    assert r.returncode == 0, r.stderr
    assert ok_target.read_text() == "x"
    # A sibling worktree is not writable.
    sibling = outside_root / "job-sibling"
    sibling.mkdir(parents=True)
    r = _run(
        sub,
        _write_probe(sibling / "x.txt"),
        env_extra={"CURATOR_WORKTREE_ROOTS": str(roots)},
    )
    assert r.returncode != 0
    assert not (sibling / "x.txt").exists()


def test_a_marker_above_the_job_folders_does_not_open_them_all(tmp_path: Path, outside_root: Path) -> None:
    roots = outside_root / "worktrees"
    (outside_root / ".alpaca-router").mkdir()
    job, neighbour = roots / "job", roots / "neighbour"
    job.mkdir(parents=True)
    neighbour.mkdir()
    r = _run(job, _write_probe(neighbour / "x.txt"), env_extra={"CURATOR_WORKTREE_ROOTS": str(roots)})
    assert r.returncode != 0
    assert not (neighbour / "x.txt").exists()


def test_a_jobs_commands_do_not_reach_the_service_that_runs_the_jobs(tmp_path: Path) -> None:
    """Curator's tests, run by a job, interrupted every review at work beside them (Dec 2026)."""
    job = _make_job(tmp_path, "job")
    outside = tmp_path.parent
    env = {"CURATOR_WORKTREE_ROOTS": str(tmp_path), "OPENCODE_BIN": "opencode"}
    assert _run(job, ["-c", "echo $OPENCODE_BIN"], env_extra=env).stdout.strip() == "/nonexistent/opencode"
    assert _run(outside, ["-c", "echo $OPENCODE_BIN"], env_extra=env).stdout.strip() == "opencode"


def test_this_suite_does_not_reach_the_live_service() -> None:
    from curator.harness import OPENCODE_BIN

    assert not Path(OPENCODE_BIN).exists() and shutil.which(OPENCODE_BIN) is None
