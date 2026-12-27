"""Upstream pins and the one place that clones them.

Training must be reproducible: the microWakeWord recipe changes quickly, so
every run checks out ``MICROWAKEWORD_COMMIT`` rather than a moving branch.
Clone/fetch only happens inside ``ensure_microwakeword``, which the CLI calls
when a run actually starts; importing the package never touches the network.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from pathlib import Path

MICROWAKEWORD_REPO = "https://github.com/kahrendt/microWakeWord.git"
#: Pinned on 2026-12-02 (main). Update deliberately, then retest the recipe.
MICROWAKEWORD_COMMIT = "4665173cd35f1cff9a61e06fc427f124766c488e"

PIPER_SAMPLE_GENERATOR_REPO = "https://github.com/rhasspy/piper-sample-generator.git"
PIPER_SAMPLE_GENERATOR_TAG = "v2.0.0"
PIPER_SAMPLE_GENERATOR_MODEL_URL = (
    "https://github.com/rhasspy/piper-sample-generator/releases/download/v2.0.0/"
    "en_US-libritts_r-medium.pt"
)


def _git(args: list[str], cwd: Path, log: Callable[[str], None]) -> None:
    log("$ git " + " ".join(args))
    subprocess.run(["git", *args], cwd=str(cwd), check=True)


def ensure_microwakeword(
    dest: str | Path,
    commit: str = MICROWAKEWORD_COMMIT,
    repo: str = MICROWAKEWORD_REPO,
    log: Callable[[str], None] = print,
) -> Path:
    """A checkout at the pinned commit, cloned or verified as needed."""
    target = Path(dest).expanduser()
    if not (target / ".git").is_dir():
        target.parent.mkdir(parents=True, exist_ok=True)
        log(f"cloning {repo} into {target}")
        subprocess.run(["git", "clone", repo, str(target)], check=True)
    _git(["fetch", "--tags", "origin"], target, log)
    _git(["checkout", "--detach", commit], target, log)
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=str(target), capture_output=True, text=True, check=True
    ).stdout.strip()
    if head != commit:
        raise RuntimeError(f"microWakeWord checkout is {head}, expected {commit}")
    return target
