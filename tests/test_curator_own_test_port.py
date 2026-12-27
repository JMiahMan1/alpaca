"""Every job's browser tests have a port of their own."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from curator import confine


def _port_in(folder: Path, **more: str) -> str:
    env = {key: value for key, value in os.environ.items() if key != "HERMETIC_PORT"}
    env.update(CURATOR_WORKTREE_ROOTS=str(folder.parent), **more)
    done = subprocess.run([sys.executable, "-I", confine.__file__, "-c", 'echo "$HERMETIC_PORT"'],
                          cwd=folder, env=env, capture_output=True, text=True, timeout=30)
    return done.stdout.strip()


def test_two_jobs_get_two_ports_and_each_keeps_its_own(tmp_path):
    one, two = tmp_path / "SharedLLM-one", tmp_path / "SharedLLM-two"
    (one / "services" / "ui").mkdir(parents=True)
    two.mkdir()
    first = _port_in(one)
    assert 20000 <= int(first) < 32000
    assert first == _port_in(one)
    assert first != _port_in(two)


def test_a_port_that_was_set_stays(tmp_path):
    folder = tmp_path / "SharedLLM-one"
    folder.mkdir()
    assert _port_in(folder, HERMETIC_PORT="4321") == "4321"
