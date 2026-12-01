"""Ensure tracked code files contain no em dashes (U+2014) or en dashes (U+2013)."""

from __future__ import annotations

import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def test_no_dashes():
    result = subprocess.run(
        ["bash", "scripts/check_no_dashes.sh"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"check_no_dashes.sh failed:\n{result.stdout}\n{result.stderr}"
