#!/usr/bin/env python3
"""restart_curator.py <checkout> <old commit> <new commit>: restarts Curator for its own new code.

It waits until no job runs, ten minutes at the latest: with a full queue that moment never comes, and until the
restart the old program works beside its new files. Jobs that still run then are stopped cleanly by Curator and go on
in their own session. A second one started meanwhile leaves. When Curator does not become healthy, the checkout
goes back to the old commit and Curator starts again with that.
"""
import fcntl
import subprocess
import sys
import time
from pathlib import Path

HOME = Path.home() / ".curator-live"
NAME = "alpaca-curator"
WAIT_MINUTES = 10
COUNT = (
    "import sqlite3;c=sqlite3.connect('file:/app/data/curator/curator.db?mode=ro',uri=True);"
    "print(c.execute(\"SELECT COUNT(*) FROM jobs WHERE state IN ('running','starting','cancelling')\").fetchone()[0])"
)


def said(*command: str) -> str:
    return subprocess.run(command, capture_output=True, text=True, errors="replace").stdout.strip()


def restart() -> bool:
    subprocess.run(["docker", "restart", "-t", "45", NAME], check=False, stdout=subprocess.DEVNULL)
    for _ in range(36):
        time.sleep(5)
        if said("docker", "inspect", "-f", "{{.State.Health.Status}}", NAME) == "healthy":
            return True
    return False


def main(place: str, old: str, new: str) -> None:
    with open(HOME / "restart.lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return
        for _ in range(WAIT_MINUTES):
            time.sleep(60)
            if said("docker", "exec", NAME, "python3", "-c", COUNT) == "0":
                break
        with open(HOME / "lock", "w") as deploys:  # not in the middle of a deploy
            fcntl.flock(deploys, fcntl.LOCK_EX)
            if restart():
                print(time.strftime("%F %T"), "curator runs", new[:9], flush=True)
                return
            # --keep: goes back without touching changes somebody made there by hand.
            subprocess.run(["git", "reset", "-q", "--keep", old], cwd=place, check=False)
            (HOME / "alpaca.live").write_text(old + "\n")
            print(time.strftime("%F %T"), "curator did not start with", new[:9], "and went back:", restart(), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
