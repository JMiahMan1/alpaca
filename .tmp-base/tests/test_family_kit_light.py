"""A phone that cannot keep up gets lighter pictures by itself; a fast one, or a page in the background, does not."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

KIT = Path(__file__).resolve().parents[1] / "arcade/family_games/_kit/kit.js"
NODE = shutil.which("node")

PAGE = """
const fs = require("fs");
const [kit, gap, hidden, kept] = [process.argv[1], +process.argv[2], process.argv[3] === "1", process.argv[4]];
const saved = kept ? { "fk:light-until": kept } : {}, classes = new Set(), frames = [];
global.window = { localStorage: { getItem: k => saved[k] ?? null, setItem: (k, v) => { saved[k] = v; } }, addEventListener() {} };
global.document = { hidden, documentElement: { classList: { toggle: (c, on) => on ? classes.add(c) : classes.delete(c) } }, addEventListener() {} };
global.requestAnimationFrame = f => frames.push(f);
eval(fs.readFileSync(kit, "utf8"));
window.FamilyKit.light.watch();
let now = 1000, n = 0;
while (frames.length && n++ < 5000 && now < 60000) { frames.shift()(now); now += gap; }
console.log(JSON.stringify({ light: classes.has("fk-light"), kept: Number(saved["fk:light-until"] || 0) > Date.now(), watching: frames.length > 0 }));
"""


def _run(gap: int, hidden: bool = False, kept: str = "") -> dict:
    if not NODE:
        pytest.skip("no Node.js")
    out = subprocess.run([NODE, "-e", PAGE, str(KIT), str(gap), "1" if hidden else "0", kept],
                         capture_output=True, text=True, timeout=30, check=False)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def test_a_slow_phone_gets_lighter_pictures_and_remembers():
    assert _run(45) == {"light": True, "kept": True, "watching": False}


def test_a_fast_phone_keeps_everything_and_is_left_alone_after_a_while():
    assert _run(16) == {"light": False, "kept": False, "watching": False}


def test_a_page_in_the_background_is_not_taken_for_a_slow_phone():
    assert not _run(1000, hidden=True)["light"]


@pytest.mark.parametrize(("until", "light"), [("99999999999999", True), ("1000", False)])
def test_it_is_remembered_for_a_while_only(until, light):
    assert _run(16, kept=until)["light"] is light
