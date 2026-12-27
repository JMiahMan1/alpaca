"""Another program may write letters that are not UTF-8: an old text file in a change, a tool's own message."""
from __future__ import annotations

import ast
from pathlib import Path

from curator.harness import subprocess_runner

CURATOR = Path(__file__).parent.parent / "curator"


def test_letters_that_are_not_utf8_do_not_stop_a_job(tmp_path):
    done = subprocess_runner(["printf", r"M\374ller"], cwd=str(tmp_path), timeout=10.0)
    assert "ller" in done.stdout


def test_no_program_is_read_in_a_way_that_can_break():
    strict = []
    for file in CURATOR.glob("*.py"):
        for call in ast.walk(ast.parse(file.read_text())):
            if not isinstance(call, ast.Call) or getattr(call.func, "attr", "") not in ("run", "Popen", "check_output"):
                continue
            names = {word.arg: word.value for word in call.keywords}
            if getattr(names.get("text"), "value", False) is True and "errors" not in names:
                strict.append(f"{file.name}:{call.lineno}")
    assert not strict
