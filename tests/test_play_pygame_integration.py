import json
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("pygame")

# Small games covering the three required branches
# 1. Crash after ~100 frames - must call flip() to drive frame counting
CRASH_GAME = """
import pygame, sys
pygame.init()
screen = pygame.display.set_mode((100, 100))
n = 0
while True:
    n += 1
    if n > 100:
        raise RuntimeError("boom")
    pygame.event.pump()
    pygame.display.flip()
"""

# 2. Running game (dummy) - full duration, moving frames
RUNNING_GAME = """
import pygame, sys
pygame.init()
screen = pygame.display.set_mode((100, 100))
while True:
    pygame.event.pump()
    pygame.display.flip()
"""

# 3. Game ending by itself (clean exit)
ENDING_GAME = """
import pygame, sys
pygame.init()
pygame.display.set_mode((100, 100))
for i in range(50):
    pygame.event.pump()
    pygame.display.flip()
sys.exit(0)
"""

# 4. Clock-based game: update + flip + tick per loop, 10 loops = 10 frames
CLOCK_GAME = """
import pygame, sys
pygame.init()
screen = pygame.display.set_mode((100, 100))
clock = pygame.time.Clock()
for i in range(10):
    pygame.event.pump()
    pygame.display.update()
    pygame.display.flip()
    clock.tick(60)
sys.exit(0)
"""

# 4b. Pure update+flip per loop (no clock): 10 loops = 10 frames
UPDATE_FLIP_GAME = """
import pygame, sys
pygame.init()
screen = pygame.display.set_mode((100, 100))
for i in range(10):
    pygame.event.pump()
    pygame.display.update()
    pygame.display.flip()
sys.exit(0)
"""

# 5. Tick-only game: no flip/update at all, frames must come from tick()
TICK_ONLY_GAME = """
import pygame, sys
pygame.init()
screen = pygame.display.set_mode((100, 100))
clock = pygame.time.Clock()
for i in range(10):
    pygame.event.pump()
    clock.tick(60)
sys.exit(0)
"""

# 6. Clock owns counting: tick first each loop, then update + two flips.
# If display also counted, frames would exceed the 10 loops.
CLOCK_OWNS_GAME = """
import pygame, sys
pygame.init()
screen = pygame.display.set_mode((100, 100))
clock = pygame.time.Clock()
for i in range(10):
    pygame.event.pump()
    clock.tick(60)
    pygame.display.update()
    pygame.display.flip()
    pygame.display.flip()
sys.exit(0)
"""

# 7. Tick once then 30 rendered flips with no further tick.
# One counted frame per rendered cycle: tick owns only the cycle it closes.
TICK_ONCE_THEN_FLIP_GAME = """
import pygame, sys
pygame.init()
screen = pygame.display.set_mode((100, 100))
clock = pygame.time.Clock()
clock.tick(60)
for i in range(30):
    pygame.event.pump()
    pygame.display.flip()
sys.exit(0)
"""

_PLAY_PYGAME = Path(__file__).resolve().parent.parent / "tools" / "play_pygame.py"


def _run_test_game(tmp_path, code, name):
    code_path = tmp_path / f"{name}.py"
    code_path.write_text(code)
    out_prefix = tmp_path / "out"
    # Execute the play_pygame script using sys.executable for hermetic tests
    res = subprocess.run(
        [sys.executable, str(_PLAY_PYGAME), str(code_path), str(out_prefix)],
        capture_output=True, text=True
    )
    # Filter out pygame info/warning lines
    stdout_lines = [line for line in res.stdout.splitlines() if not line.startswith("pygame ")]
    return json.loads(stdout_lines[-1])


@pytest.mark.needs_pygame
def test_play_pygame_branches(tmp_path):
    """Test pygame runner with crash, running, and ending game scenarios."""
    # Test 1: Crash game - should crash around frame 100-115
    res1 = _run_test_game(tmp_path, CRASH_GAME, "crash_game")
    assert res1["error"] != "", "Crash game should have an error"
    assert 90 <= res1["frames"] <= 115, f"Crash game frames should be 90-115, got {res1['frames']}"
    assert res1["ended"] is False, "Crash game should not have ended normally"

    # Test 2: Running game - should run full duration without error
    res2 = _run_test_game(tmp_path, RUNNING_GAME, "running_game")
    assert res2["error"] == "", f"Running game should have no error, got: {res2.get('error', '')}"
    assert res2["frames"] == 960, f"Running game should have 960 frames, got {res2['frames']}"
    assert res2["ended"] is False, "Running game should not have ended (runs forever)"

    # Test 3: Ending game - should exit cleanly after 50 frames
    res3 = _run_test_game(tmp_path, ENDING_GAME, "ending_game")
    assert res3["ended"] is True, "Ending game should have ended"
    assert res3["error"] == "", f"Ending game should have no error, got: {res3.get('error', '')}"
    assert res3["frames"] == 50, f"Ending game should have 50 frames, got {res3['frames']}"

    # Test 4: Clock-based game - update+flip+tick per loop, 10 loops = 10 frames
    res4 = _run_test_game(tmp_path, CLOCK_GAME, "clock_game")
    assert res4["error"] == "", f"Clock game should have no error, got: {res4.get('error', '')}"
    assert res4["ended"] is True, "Clock game should have ended"
    assert res4["frames"] == 10, f"Clock game should have 10 frames (one per loop), got {res4['frames']}"

    # Test 4b: Pure update+flip per loop (no clock) - 10 loops = 10 frames
    res4b = _run_test_game(tmp_path, UPDATE_FLIP_GAME, "update_flip_game")
    assert res4b["error"] == "", f"Update+flip game should have no error, got: {res4b.get('error', '')}"
    assert res4b["ended"] is True, "Update+flip game should have ended"
    assert res4b["frames"] == 10, f"Update+flip game should have 10 frames (one per loop), got {res4b['frames']}"

    # Test 5: Tick-only game proves frames are counted by tick(), not flip/update
    res5 = _run_test_game(tmp_path, TICK_ONLY_GAME, "tick_only_game")
    assert res5["error"] == "", f"Tick-only game should have no error, got: {res5.get('error', '')}"
    assert res5["ended"] is True, "Tick-only game should have ended"
    assert res5["frames"] == 10, f"Tick-only game should have 10 frames from tick(), got {res5['frames']}"

    # Test 6: Clock owns counting when present - tick first, then update/flip/flip
    # per loop must still be exactly one frame per loop.
    res6 = _run_test_game(tmp_path, CLOCK_OWNS_GAME, "clock_owns_game")
    assert res6["error"] == "", f"Clock-owns game should have no error, got: {res6.get('error', '')}"
    assert res6["ended"] is True, "Clock-owns game should have ended"
    assert res6["frames"] == 10, f"Clock-owns game should have 10 frames (one per loop), got {res6['frames']}"

    # Test 7: one counted frame per rendered cycle; a tick owns only the cycle it
    # closes, it does not suppress later rendered frames.
    # One tick then 30 rendered flips with no further tick = 1 + 30 = 31 frames.
    res7 = _run_test_game(tmp_path, TICK_ONCE_THEN_FLIP_GAME, "tick_once_then_flip_game")
    assert res7["error"] == "", f"Tick-once-then-flip game should have no error, got: {res7.get('error', '')}"
    assert res7["ended"] is True, "Tick-once-then-flip game should have ended"
    assert res7["frames"] == 31, f"Tick-once-then-flip game should have 31 frames (1 tick-owned cycle + 30 presented cycles), got {res7['frames']}"
