"""The helper on a second card is a process of its own, so that it leaves nothing on the card."""

from __future__ import annotations

import sys
import textwrap
import time

import pytest

import tts_helper

#: The other side of the pipe with a made-up voice instead of Kokoro.
PROGRAM = """
import sys, types
import numpy as np
class Pipe:
    def __init__(self, **_): print("a library prints this")
    def __call__(self, text, **options):
        if text == "full": raise RuntimeError("CUDA out of memory")
        yield types.SimpleNamespace(audio=np.full(3, len(text) * options.get("speed", 1), dtype="float32"))
class Model:
    def __init__(self, **_): pass
    def to(self, _): return self
    def eval(self): return self
sys.modules["kokoro"] = types.SimpleNamespace(KModel=Model, KPipeline=Pipe)
import tts_helper
tts_helper.IDLE_S = 0.5
tts_helper._serve(1, "m")
"""


@pytest.fixture
def helper(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", ":".join(sys.path))
    one = tts_helper.Helper(1, "m", [sys.executable, "-c", textwrap.dedent(PROGRAM)])
    yield one
    one.stop()


def test_it_speaks_line_after_line_and_ends_by_itself(helper):
    assert helper.wait_ready(lambda: True)
    assert [float(helper.say(text, {"speed": 2})[0][0]) for text in ("abc", "hello")] == [6.0, 10.0]
    until = time.monotonic() + 10
    while helper.alive() and time.monotonic() < until:
        time.sleep(0.05)
    assert not helper.alive(), "nothing to say: the process and its memory are gone"
    with pytest.raises(tts_helper.HelperGone):
        helper.say("late", {})


def test_a_full_card_is_told_and_ends_the_helper(helper):
    assert helper.wait_ready(lambda: True)
    with pytest.raises(tts_helper.HelperGone, match="out of memory"):
        helper.say("full", {})


def test_nobody_waits_for_a_helper_when_everything_is_said(helper):
    begun = time.monotonic()
    assert not helper.wait_ready(lambda: False)
    assert time.monotonic() - begun < 1
