#!/usr/bin/env python3
"""Restarts Curator once no job runs, after three hours at the latest; a second one started meanwhile leaves.

Jobs that still run then are stopped cleanly by Curator and go on in their own session.
"""
import fcntl
import subprocess
import sys
import time
from pathlib import Path

COUNT = (
    "import sqlite3;c=sqlite3.connect('file:/app/data/curator/curator.db?mode=ro',uri=True);"
    "print(c.execute(\"SELECT COUNT(*) FROM jobs WHERE state IN ('running','starting','cancelling')\").fetchone()[0])"
)

with open(Path.home() / ".curator-live" / "restart.lock", "w") as lock:
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.exit(0)
    for _ in range(180):
        time.sleep(60)
        said = subprocess.run(["docker", "exec", "alpaca-curator", "python3", "-c", COUNT], capture_output=True, text=True)
        if said.stdout.strip() == "0":
            break
    subprocess.run(["docker", "restart", "-t", "45", "alpaca-curator"], check=True, stdout=subprocess.DEVNULL)
    print(time.strftime("%F %T"), "curator restarted", flush=True)
