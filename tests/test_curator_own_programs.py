"""A job's commands see and stop the programs of that job only."""
from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

import pytest

import curator.checks as checks
from curator import opencode_setup

OWN = Path(__file__).resolve().parents[1] / "curator" / "own_programs"
CONFINE = Path(__file__).resolve().parents[1] / "curator" / "confine.py"
pytestmark = pytest.mark.skipif(not Path("/usr/bin/pgrep").exists() or not Path("/proc/self/cwd").exists(), reason="Linux only")


def start(folder: Path, command: str, **kwargs) -> subprocess.Popen:
    env = {**os.environ, "CURATOR_WORKTREE_ROOTS": str(folder.parent)}
    return subprocess.Popen(["python3", "-I", str(CONFINE), "-c", command], cwd=folder / "ui", env=env,
                            start_new_session=True, **kwargs)


def in_job(folder: Path, command: str, timeout: float = 20) -> subprocess.CompletedProcess:
    program = start(folder, command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        out, err = program.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        program.kill()
        raise
    return subprocess.CompletedProcess(command, program.returncode, out, err)


@pytest.fixture
def two_jobs(tmp_path):
    """Two jobs, each with a program of the same name at work."""
    folders = [tmp_path / "one", tmp_path / "two"]
    programs = []
    for folder in folders:
        (folder / "ui").mkdir(parents=True)
        programs.append(start(folder, "exec -a 'node playwright test' sleep 60"))
    time.sleep(1.0)
    yield folders, programs
    for program in programs:
        program.kill()
        program.wait()


def test_a_program_left_in_the_background_is_still_the_jobs(two_jobs):
    (one, _two), _programs = two_jobs
    in_job(one, "(exec -a 'left behind' sleep 60) >/dev/null 2>&1 &")
    assert in_job(one, "pgrep -c -f 'left behind'").stdout.strip() == "1"
    assert in_job(_two, "pgrep -c -f 'left behind'").stdout.strip() == "0"
    in_job(one, "pkill -f 'left behind'")
    time.sleep(0.3)
    assert in_job(one, "pgrep -c -f 'left behind'").stdout.strip() == "0"


def test_a_wait_does_not_find_itself_or_another_job(two_jobs):
    (one, _two), (mine, _theirs) = two_jobs
    mine.kill()
    mine.wait()
    done = in_job(one, 'while pgrep -f "playwright test" >/dev/null 2>&1; do sleep 1; done; echo DONE', timeout=10)
    assert done.stdout.strip() == "DONE", done.stderr


def test_pgrep_finds_the_own_program(two_jobs):
    (one, _two), (mine, _theirs) = two_jobs
    assert in_job(one, "pgrep -f 'playwright test'").stdout.split() == [str(mine.pid)]
    assert in_job(one, "pgrep -c -f 'playwright test'").stdout.strip() == "1"
    assert in_job(one, "pgrep -af 'playwright test'").stdout.startswith(f"{mine.pid} node playwright test")
    nothing = in_job(one, "pgrep -f 'no such program'")
    assert nothing.returncode == 1 and nothing.stdout == ""


@pytest.mark.parametrize("command", ["pkill -f playwright", "pkill -9 -f playwright", "pkill -f -KILL playwright", "pkill --signal TERM -f playwright"])
def test_pkill_leaves_the_other_job_alone(two_jobs, command):
    (one, _two), (mine, theirs) = two_jobs
    assert in_job(one, command + "; echo still here").stdout.strip() == "still here"
    assert mine.wait(timeout=5) != 0
    assert theirs.poll() is None


def test_the_children_of_a_program_can_be_stopped(two_jobs):
    (one, _two), _programs = two_jobs
    done = in_job(one, "sleep 50 & pkill -P $$ -x sleep; wait; echo ended", timeout=10)
    assert done.stdout.strip() == "ended" and "Traceback" not in done.stderr


def test_checks_never_name_the_live_shell():
    assert checks._sanitized_check_env()["CURATOR_CONFINE_SHELL"] != str(Path.home() / ".local/bin/curator-confine")


def test_a_replaced_shell_is_put_back(tmp_path, monkeypatch):
    target = tmp_path / "curator-confine"
    monkeypatch.setenv("CURATOR_CONFINE_SHELL", str(target))
    opencode_setup.install_confine_shell()
    right = target.read_text()
    target.write_text(right.replace(str(CONFINE), "/somewhere/a-job/curator/confine.py"))
    opencode_setup.keep_confine_shell()
    assert target.read_text() == right
    target.unlink()
    opencode_setup.keep_confine_shell()
    assert target.read_text() == right
