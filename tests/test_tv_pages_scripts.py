"""Every script of the TV pages is one a browser can read: a slip in one line leaves an empty board."""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

TEMPLATES = Path(__file__).resolve().parents[1] / "arcade/templates"
PAGES = sorted(p.name for p in TEMPLATES.glob("*.html"))


@pytest.mark.parametrize("page", PAGES)
def test_the_scripts_of_the_page_can_be_read(page, tmp_path):
    node = shutil.which("node")
    if not node:
        pytest.skip("no Node.js")
    text = (TEMPLATES / page).read_text(encoding="utf-8")
    for number, (kind, script) in enumerate(re.findall(r"<script([^>]*)>(.*?)</script>", text, re.S)):
        if "src=" in kind or "json" in kind:
            continue
        # What the server fills in counts as a value, its own commands as nothing.
        script = re.sub(r"\{%.*?%\}", "", re.sub(r"\{\{.*?\}\}", "0", script, flags=re.S), flags=re.S)
        file = tmp_path / f"{number}.js"
        file.write_text(script, encoding="utf-8")
        out = subprocess.run([node, "--check", str(file)], capture_output=True, text=True, timeout=30, check=False)
        assert out.returncode == 0, f"{page}, script {number}: {out.stderr[:400]}"
