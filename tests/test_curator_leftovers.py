"""Commands a job left behind are stopped, and nothing else is."""

from __future__ import annotations

import os
import subprocess
import sys
import time

import pytest

from curator import leftovers
from curator.leftovers import Process, find_leftovers, timeout_limit

ROOT = "/work"
JOB = "/work/job"
SERVER = Process(50, 1, 9000, 10, "/work/job", ("node", "/usr/bin/opencode", "serve", "--service"))
CURATOR = Process(10, 1, 9000, 10, "/app", ("python3", "-m", "curator"))


def _find(*processes: Process, busy: tuple[str, ...] = (JOB,)) -> dict[int, str]:
    return find_leftovers((SERVER, CURATOR, *processes), roots=[ROOT], busy_folders=busy, own_pid=10)


@pytest.mark.parametrize(("argv", "limit"), [
    (("timeout", "60", "pytest"), 60), (("/usr/bin/timeout", "-k", "5", "2m", "pytest"), 120),
    (("timeout", "--signal=INT", "1.5h", "x"), 5400), (("timeout", "0", "x"), None),
    (("pytest", "60"), None), (("timeout", "--help"), None), ((), None),
])
def test_the_limit_is_read_from_the_command(argv, limit):
    assert timeout_limit(argv) == limit


def test_a_command_that_ignored_its_own_limit_is_ended_with_its_children():
    shell = Process(60, 50, 500, 0, JOB, ("bash", "-c", "timeout 60 pytest"))
    found = _find(shell, Process(61, 60, 500, 0, JOB, ("timeout", "60", "pytest")),
                  Process(62, 61, 500, 480, JOB, ("python3", "-m", "pytest")))
    assert set(found) == {61, 62}


def test_a_command_within_its_limit_goes_on():
    assert not _find(Process(61, 50, 80, 0, JOB, ("timeout", "60", "pytest")))


def test_commands_of_a_job_that_is_over_are_ended():
    left = Process(61, 50, 200, 1, JOB, ("npm", "run", "dev"))
    assert set(_find(left, busy=())) == {61}
    assert not _find(left)


def test_a_folder_with_a_similar_name_is_another_folder():
    assert set(_find(Process(61, 50, 200, 1, "/work/job-2", ("npm",)))) == {61}


def test_what_curator_itself_is_running_is_not_ended_as_a_leftover():
    assert not _find(Process(61, 10, 200, 1, JOB, ("git", "status")), busy=())


def test_an_abandoned_busy_command_is_ended_but_a_quiet_one_is_not():
    assert set(_find(Process(61, 1, 4000, 3900, JOB, ("python3", "diag.py")),
                     Process(62, 1, 4000, 5, JOB, ("npm", "run", "dev")))) == {61}


def test_the_server_curator_and_a_person_are_never_touched():
    person = Process(70, 0, 9000, 0, JOB, ("bash",))
    theirs = Process(71, 70, 9000, 8000, JOB, ("timeout", "1", "sleep"))
    assert not _find(person, theirs, busy=())


def test_nothing_outside_the_job_folders_is_touched():
    assert not _find(Process(61, 1, 9000, 9000, "/home", ("timeout", "1", "x")), busy=())


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
def test_a_real_command_that_ignores_being_asked_is_gone(tmp_path, monkeypatch):
    monkeypatch.setattr(leftovers, "TIMEOUT_GRACE_S", 0.2)
    code = "import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('ready', flush=True); time.sleep(60)"
    run = subprocess.Popen(["timeout", "1", sys.executable, "-c", code], cwd=tmp_path, stdout=subprocess.PIPE, text=True)
    try:
        assert run.stdout.readline().strip() == "ready"
        time.sleep(1.6)
        assert run.poll() is None, "timeout alone should not have ended it"
        stopped = leftovers.stop_leftovers([str(tmp_path)], [str(tmp_path)])
        assert len(stopped) == 2
        assert run.wait(5) != 0
        assert not [p for p in leftovers.read_processes() if p.cwd == str(tmp_path)]
        assert os.getpid() in {p.pid for p in leftovers.read_processes()}
    finally:
        run.kill()
