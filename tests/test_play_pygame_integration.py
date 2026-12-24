import json
import os
import subprocess
import pytest
from pathlib import Path

# Small games covering the three required branches
# 1. Crash after ~100 frames
CRASH_GAME = """
import pygame, sys, os
pygame.init()
pygame.display.set_mode((100, 100))
n = 0
while True:
    n += 1
    if n > 100:
        raise RuntimeError("boom")
    pygame.event.pump()
"""

# 2. Running game (dummy)
RUNNING_GAME = """
import pygame, sys, time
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

def _run_test_game(tmp_path, code, name):
    code_path = tmp_path / f"{name}.py"
    code_path.write_text(code)
    out_prefix = tmp_path / "out"
    # Execute the play_pygame script
    res = subprocess.run(
        [".venv/bin/python3", "tools/play_pygame.py", str(code_path), str(out_prefix)],
        capture_output=True, text=True
    )
    # Filter out pygame info/warning lines
    stdout_lines = [line for line in res.stdout.splitlines() if not line.startswith("pygame ")]
    return json.loads(stdout_lines[-1])

def test_play_pygame_branches(tmp_path):
    # Test 1: Crash
    res1 = _run_test_game(tmp_path, CRASH_GAME, "crash")
    assert res1["error"] != ""
    assert res1["frames"] <= 110
    
    # Test 2: Running
    res2 = _run_test_game(tmp_path, RUNNING_GAME, "running")
    assert res2["error"] == ""
    assert res2["frames"] == 960 # Full duration
    
    # Test 3: Ending
    res3 = _run_test_game(tmp_path, ENDING_GAME, "ending")
    assert res3["ended"] is True
    assert res3["error"] == ""
