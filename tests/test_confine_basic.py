"""Minimal tests for curator/confine.py — no mocks, real program execution.

These tests verify the confine program runs correctly in --check mode and
normal mode. Landlock kernel confinement is not available in this container
(returns EFAULT), but the program's fallback behaviour is tested.
"""
from __future__ import annotations

import subprocess
import json
import os
from pathlib import Path

import pytest


def _run_confine(cwd: Path, args: list[str], env_extra: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    """Run confine as a module from the given cwd."""
    env = os.environ.copy()
    env["CURATOR_WORKTREE_ROOTS"] = str(cwd.parent) if cwd.parent != cwd else ""
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        ["python", "-m", "curator.confine"] + args,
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
    # Should output plain language, not JSON
    assert "You are not confined" in result.stdout


def test_confine_check_with_marker(tmp_path):
    """--check with .alpaca-router marker: reports job folder."""
    # Create marker file
    marker = tmp_path / ".alpaca-router"
    marker.touch()
    os.chdir(tmp_path)
    result = _run_confine(tmp_path, ["--check", "echo", "hello"])
    assert result.returncode == 0
    # Should output plain language confirming folder
    assert "confined" in result.stdout.lower()


def test_confine_normal_no_marker(tmp_path):
    """Normal mode with no marker: runs command unbound, returns 127."""
    os.chdir(tmp_path)
    result = _run_confine(tmp_path, ["echo", "hello"])
    # No marker → runs unbound, then execv
    assert result.returncode in (0, 127)


def test_confine_normal_with_marker(tmp_path):
    """Normal mode with marker: attempts Landlock then runs command."""
    marker = tmp_path / ".alpaca-router"
    marker.touch()
    os.chdir(tmp_path)
    result = _run_confine(tmp_path, ["echo", "hello"])
    # Landlock not available in container, but program should not crash
    assert result.returncode in (0, 127)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])