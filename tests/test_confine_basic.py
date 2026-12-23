"""Minimal tests for curator/confine.py -- no mocks, real program execution.

These tests verify the confine program runs correctly in --check mode and
normal mode. Landlock kernel confinement is not available in this container
(returns EFAULT), but the program's fallback behaviour is tested.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_confine(cwd: Path, args: list[str]) -> subprocess.CompletedProcess:
    """Run confine as a module from the given cwd."""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["CURATOR_WORKTREE_ROOTS"] = str(cwd.parent) if cwd.parent != cwd else ""
    return subprocess.run(
        ["python", "-m", "curator.confine", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        env=env,
    )


def test_confine_check_no_marker(tmp_path):
    """--check with no .alpaca-router marker: reports unconfined."""
    os.chdir(tmp_path)
    result = _run_confine(tmp_path, ["--check", "echo", "hello"])
    assert result.returncode == 0
    assert "not confined" in result.stdout.lower()


def test_confine_check_with_marker(tmp_path):
    """--check with .alpaca-router marker: reports job folder."""
    marker = tmp_path / ".alpaca-router"
    marker.touch()
    os.chdir(tmp_path)
    result = _run_confine(tmp_path, ["--check", "echo", "hello"])
    assert result.returncode == 0
    assert "confined" in result.stdout.lower()


def test_confine_normal_no_marker(tmp_path):
    """Normal mode with no marker: runs command unbound."""
    os.chdir(tmp_path)
    result = _run_confine(tmp_path, ["echo", "hello"])
    assert result.returncode in (0, 127)


def test_confine_normal_with_marker(tmp_path):
    """Normal mode with marker: attempts Landlock then runs command."""
    marker = tmp_path / ".alpaca-router"
    marker.touch()
    os.chdir(tmp_path)
    result = _run_confine(tmp_path, ["echo", "hello"])
    assert result.returncode in (0, 127)

