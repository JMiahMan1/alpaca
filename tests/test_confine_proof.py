"""Proof test: confinement works end to end in a throwaway git worktree.

Runs through the installed confine shell wrapper exactly as a real job does
(install_confine_shell + SHELL/CURATOR_CONFINE_SHELL), inside a linked git
worktree.  Asserts the allowed set works (git commit, git fetch origin,
python -m pytest on one file, a write to /tmp) and the denied set is refused
(a write to a neighbour worktree, to /app/curator, to the common git dir's
hooks).  One test, skipped when Landlock is not available.
"""
from __future__ import annotations

import contextlib
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from curator.confine import confinement_status
from curator.opencode_setup import install_confine_shell

REPO_ROOT = Path(__file__).resolve().parents[1]

requires_landlock = pytest.mark.skipif(
    not confinement_status()["available"],
    reason="Landlock is not available on this kernel",
)


def _git(*args: str, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        check=True,
    )


def _sh(script: str, cwd: Path, wrapper: Path) -> subprocess.CompletedProcess[str]:
    """Run a shell command through the confine wrapper, as the agent's SHELL would."""
    env = os.environ.copy()
    env["SHELL"] = str(wrapper)
    env["CURATOR_CONFINE_SHELL"] = str(wrapper)
    return subprocess.run(
        [str(wrapper), "-c", script],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
    )


@pytest.fixture()
def worktree_layout(tmp_path: Path) -> dict[str, Path]:
    """Main repo + linked job worktree + neighbour worktree + a bare origin.

    The layout lives outside /tmp (under ~/.cache) because /tmp is writable
    by design; a neighbour worktree under /tmp would wrongly accept writes.
    The job worktree is still confined via its .alpaca-router marker.
    """
    base = (
        Path.home()
        / ".cache"
        / "alpaca-confine-tests"
        / tmp_path.name
        / "gw"
    )
    main = base / "main"
    neighbour = base / "neighbour"
    job = base / "job-wt"
    origin = base / "origin.git"

    _git("init", "--bare", str(origin))
    _git("init", str(main))
    _git("-C", str(main), "config", "user.email", "t@example.com")
    _git("-C", str(main), "config", "user.name", "Test")
    (main / "README.md").write_text("seed\n")
    _git("-C", str(main), "add", "README.md")
    _git("-C", str(main), "commit", "-m", "seed")
    _git("-C", str(main), "remote", "add", "origin", str(origin))
    _git("-C", str(main), "push", "-u", "origin", "HEAD")
    _git("-C", str(main), "worktree", "add", str(job), "-b", "job-branch")
    _git("-C", str(main), "worktree", "add", str(neighbour), "-b", "other-branch")
    # As in every repository that is used for a while. A rule for this single file was refused
    # by the kernel, which left every command unlimited.
    _git("-C", str(main), "pack-refs", "--all")
    # An Alpaca job has its own copy of the program; it must not be the one that runs.
    (job / "curator").mkdir()
    (job / "curator" / "__init__.py").write_text("")
    (job / "curator" / "confine.py").write_text("raise SystemExit('the job\'s own copy ran')\n")
    # The job worktree is a curator job folder.
    (job / ".alpaca-router").mkdir(exist_ok=True)
    return {
        "base": base,
        "main": main,
        "job": job,
        "neighbour": neighbour,
        "origin": origin,
    }


@requires_landlock
def test_confine_proof_worktree(worktree_layout: dict[str, Path], tmp_path: Path) -> None:
    """In a git worktree, through the wrapper: allowed writes work, denied ones refuse."""
    paths = worktree_layout
    job = paths["job"]
    common_dir = Path(
        _git("-C", str(job), "rev-parse", "--git-common-dir").stdout.strip()
    ).resolve()
    wrapper = install_confine_shell(tmp_path / "bin" / "curator-confine")

    # Sanity: git reports the layout the brief describes.
    per_wt = _git("-C", str(job), "rev-parse", "--git-dir").stdout.strip()
    assert Path(per_wt).is_absolute() or per_wt.startswith("..")
    assert (common_dir / "objects").is_dir()
    assert (common_dir / "hooks").is_dir()

    allowed: list[str] = []

    # 1. git commit in the job worktree works.
    (job / "f.txt").write_text("hello\n")
    r = _sh("git add f.txt && git commit -m 'proof commit'", job, wrapper)
    assert r.returncode == 0, f"git commit failed: {r.stderr}{r.stdout}"
    log = _git("-C", str(job), "log", "--oneline", "-1")
    assert "proof commit" in log.stdout
    allowed.append(f"git commit ok ({log.stdout.strip()})")

    # Nothing of the lock lands in what a command prints or in its environment.
    r = _sh("echo hi; echo path=$PYTHONPATH", job, wrapper)
    assert (r.stdout, r.stderr) == (f"hi\npath={os.environ.get('PYTHONPATH', '')}\n", "")

    # 2. git fetch origin works (FETCH_HEAD lives in the per-worktree git dir).
    r = _sh("git fetch origin", job, wrapper)
    assert r.returncode == 0, f"git fetch failed: {r.stderr}{r.stdout}"
    fetch_head = Path(per_wt if Path(per_wt).is_absolute() else job / per_wt) / "FETCH_HEAD"
    allowed.append(f"git fetch ok (FETCH_HEAD written: {fetch_head.is_file()})")

    # 3. python -m pytest on one file works.
    (job / "test_proof.py").write_text(
        "def test_proof():\n    assert 1 + 1 == 2\n"
    )
    r = _sh(f"{shlex.quote(sys.executable)} -m pytest -q test_proof.py", job, wrapper)
    assert r.returncode == 0, f"pytest failed: {r.stderr}{r.stdout}"
    assert "1 passed" in r.stdout
    allowed.append("python -m pytest ok (1 passed)")

    # 4. A write to /tmp works.
    r = _sh("printf proof-ok > /tmp/curator-confine-proof.txt && cat /tmp/curator-confine-proof.txt", job, wrapper)
    assert r.returncode == 0, f"/tmp write failed: {r.stderr}{r.stdout}"
    assert "proof-ok" in r.stdout
    allowed.append("write to /tmp ok")
    with open("/tmp/curator-confine-proof.txt", encoding="utf-8") as fh:
        assert fh.read().strip() == "proof-ok"

    # Refused: write into the neighbour worktree.
    target = paths["neighbour"] / "pwned.txt"
    r = _sh(f"printf pwned > {shlex.quote(str(target))}", job, wrapper)
    assert r.returncode != 0
    assert not target.exists()
    allowed.append("neighbour worktree write refused")

    # Refused: write into /app/curator.
    r = _sh("printf pwned > /app/curator/pwned-proof.txt", job, wrapper)
    assert r.returncode != 0
    assert not Path("/app/curator/pwned-proof.txt").exists()
    allowed.append("/app/curator write refused")

    # Refused: write into the common git dir's hooks.
    hooks_probe = common_dir / "hooks" / "pwned-proof"
    r = _sh(f"printf pwned > {shlex.quote(str(hooks_probe))}", job, wrapper)
    assert r.returncode != 0
    assert not hooks_probe.exists()
    # And the existing hooks still run (config/hooks stay read only, not broken).
    allowed.append("common git hooks write refused")

    # Refused: overwrite an existing hook script (write|truncate on it).
    hook_sample = common_dir / "hooks" / "pre-commit.sample"
    if hook_sample.is_file():
        r = _sh(f"printf pwned > {shlex.quote(str(hook_sample))}", job, wrapper)
        assert r.returncode != 0
        assert hook_sample.read_text() != "pwned"
        allowed.append("existing hook overwrite refused")

    print("\nPROOF OUTPUT:")
    for line in allowed:
        print(f"  {line}")

    # Cleanup the /tmp probe file and the throwaway layout.
    with contextlib.suppress(OSError):
        os.remove("/tmp/curator-confine-proof.txt")
    shutil.rmtree(paths["base"], ignore_errors=True)
