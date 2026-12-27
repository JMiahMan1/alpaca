"""Paths, environment defaults and the privacy guard for the data directory.

Real family recordings are children's voices. They must never enter git and
must never be uploaded anywhere. The default data directory is outside the
repository (``~/.local/share/alpaca-wakeword``), and ``assert_private_data_dir``
refuses a location inside the checkout unless git ignores it.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ENV_DATA_DIR = "WAKEWORD_DATA_DIR"
ENV_AUDIO_URL = "AUDIO_SERVER_URL"
ENV_FAMILY_TOKEN = "WAKEWORD_FAMILY_TOKEN"

#: The audio-server is published on 8082 by docker compose.
DEFAULT_AUDIO_URL = "http://localhost:8082"
#: A private data dir outside the checkout; override with WAKEWORD_DATA_DIR.
DEFAULT_DATA_DIR = Path.home() / ".local" / "share" / "alpaca-wakeword"


def data_root(value: str | Path | None = None) -> Path:
    """The data dir, created if needed, and proven safe to hold family clips."""
    resolved = Path(value or os.getenv(ENV_DATA_DIR) or DEFAULT_DATA_DIR).expanduser().resolve()
    assert_private_data_dir(resolved)
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def audio_server_url(value: str | None = None) -> str:
    return (value or os.getenv(ENV_AUDIO_URL) or DEFAULT_AUDIO_URL).rstrip("/")


def _git_ignores(path: Path) -> bool:
    try:
        done = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "check-ignore", "-q", str(path)],
            capture_output=True,
            check=False,
        )
    except OSError:
        return False
    return done.returncode == 0


def inside_repo(path: str | Path) -> bool:
    try:
        Path(path).resolve().relative_to(REPO_ROOT)
    except ValueError:
        return False
    return True


def assert_private_data_dir(path: str | Path) -> Path:
    """Refuse a family-clip directory git would track.

    A path under the checkout is acceptable only when the repository ignores
    it (``data/`` is ignored today). Anything else means a child's voice could
    be committed by accident, so it fails loudly instead.
    """
    resolved = Path(path).expanduser().resolve()
    if inside_repo(resolved) and not _git_ignores(resolved):
        raise ValueError(
            f"{resolved} is inside the git checkout and not ignored; family recordings "
            f"must live outside the repo or under an ignored directory. Set {ENV_DATA_DIR}."
        )
    return resolved


# -- layout -----------------------------------------------------------------


def positives_dir(root: Path) -> Path:
    return root / "positives"


def shifted_dir(root: Path) -> Path:
    return root / "positives_shifted"


def negatives_dir(root: Path) -> Path:
    return root / "negatives"


def family_dir(root: Path) -> Path:
    return root / "family"


def ambient_dir(root: Path) -> Path:
    return root / "ambient"


def features_dir(root: Path) -> Path:
    return root / "features"


def models_dir(root: Path) -> Path:
    return root / "models"


def reports_dir(root: Path) -> Path:
    return root / "reports"


def ensure_layout(root: Path) -> dict[str, Path]:
    """Create and return every directory the pipeline writes to."""
    layout = {
        "root": root,
        "positives": positives_dir(root),
        "shifted": shifted_dir(root),
        "negatives": negatives_dir(root),
        "family": family_dir(root),
        "ambient": ambient_dir(root),
        "features": features_dir(root),
        "models": models_dir(root),
        "reports": reports_dir(root),
    }
    for path in layout.values():
        path.mkdir(parents=True, exist_ok=True)
    return layout
