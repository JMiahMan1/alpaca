import json
import subprocess
import sys
from pathlib import Path

import pytest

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
