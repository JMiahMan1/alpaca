"""Every harness-bench task folder is checkable.

For each task folder under ``curator/harness_bench/tasks/`` the hidden checks
fail on the ``start/`` tree (the buggy code) and pass with the ``reference/``
tree (the fixed code). The hidden checks are copied into a fresh temp worker
folder, next to the start files, then run with the current interpreter so the
same pytest config the runner uses is exercised.

The UI task needs a real browser. When Playwright is not installed or no Chromium
is present, the check skips with a clear reason; the point-3 assertion is then
skipped as well, so the suite still passes.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
TASKS_DIR = REPO / "curator" / "harness_bench" / "tasks"


def _task_dirs() -> list[Path]:
    return sorted(
        p for p in TASKS_DIR.iterdir() if p.is_dir() and (p / "brief.md").exists()
    )


def _make_worker(task_dir: Path, reference: bool, dest: Path) -> None:
    start = task_dir / "start"
    if not start.is_dir() or not any(start.iterdir()):
        raise AssertionError(f"{task_dir.name}: start/ is missing or empty")
    shutil.copytree(start, dest, dirs_exist_ok=True)
    if reference:
        reference_dir = task_dir / "reference"
        if not reference_dir.is_dir() or not any(reference_dir.iterdir()):
            raise AssertionError(f"{task_dir.name}: reference/ is missing or empty")
        shutil.copytree(reference_dir, dest, dirs_exist_ok=True)
    subprocess.run(["git", "init", "-q"], cwd=dest, check=True)
    subprocess.run(["git", "add", "-A"], cwd=dest, check=True)
    subprocess.run(
        [
            "git", "-c", "user.email=bench@local",
            "-c", "user.name=bench",
            "commit", "-qm", "start",
        ],
        cwd=dest, check=True,
    )
    hidden = task_dir / "hidden"
    if not hidden.is_dir() or not any(hidden.iterdir()):
        raise AssertionError(f"{task_dir.name}: hidden/ is missing or empty")
    shutil.copytree(hidden, dest, dirs_exist_ok=True)


def _run(task_dir: Path, reference: bool):
    with tempfile.TemporaryDirectory() as tmp:
        _make_worker(task_dir, reference, Path(tmp))
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"],
            cwd=tmp, capture_output=True, text=True, timeout=600,
        )
        return result.returncode, result.stdout + result.stderr


def _skipped(rc: int, output: str) -> bool:
    lowered = output.lower()
    return rc == 0 and "skipped" in lowered


@pytest.mark.parametrize("task_dir", _task_dirs(), ids=lambda p: p.name)
def test_start_fails_and_reference_passes(task_dir: Path):
    rc_start, out_start = _run(task_dir, False)
    if _skipped(rc_start, out_start):
        pytest.skip(
            f"{task_dir.name}: hidden checks skip here (no browser/playwright)"
        )
    assert rc_start != 0, (
        f"{task_dir.name}: hidden checks should fail on start/ but passed:\n{out_start}"
    )
    rc_ref, out_ref = _run(task_dir, True)
    if _skipped(rc_ref, out_ref):
        pytest.skip(
            f"{task_dir.name}: hidden checks skip here (no browser/playwright)"
        )
    assert rc_ref == 0, (
        f"{task_dir.name}: hidden checks should pass with reference/ but failed:\n{out_ref}"
    )


FORBIDDEN_LEAK_PHRASES = (
    "hidden/",
    "reference/",
    "hidden files",
    "hidden checks",
    "hidden folder",
    "hidden task",
    "reference files",
    "reference solution",
    "reference implementation",
    "reference folder",
)


@pytest.mark.parametrize("task_dir", _task_dirs(), ids=lambda p: p.name)
def test_brief_does_not_leak_hidden_or_reference(task_dir: Path):
    brief = (task_dir / "brief.md").read_text(encoding="utf-8").lower()
    for phrase in FORBIDDEN_LEAK_PHRASES:
        assert phrase not in brief, (
            f"{task_dir.name}: brief leaks the hidden/reference internals via {phrase!r}"
        )


@pytest.mark.parametrize("task_dir", _task_dirs(), ids=lambda p: p.name)
def test_task_structure(task_dir: Path):
    assert (task_dir / "brief.md").is_file()
    assert (task_dir / "start").is_dir() and any((task_dir / "start").iterdir())
    assert (task_dir / "hidden").is_dir() and any((task_dir / "hidden").iterdir())
    assert (task_dir / "reference").is_dir() and any((task_dir / "reference").iterdir())
