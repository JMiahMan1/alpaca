"""Stops commands that a job left behind.

A job's shell commands are started by OpenCode's shared server, not by the job's own process, so ending the job
never reached them. ``timeout 60 pytest ...`` did not help either: it asks politely once, and a hung test server
ignores that and keeps a processor core busy for days. This looks at the processes themselves:

* a command that outlived its own ``timeout`` is ended for good, whatever the job is doing;
* a command in the folder of a job that is over is ended;
* a command whose parent is gone and that keeps burning processor time for half an hour is ended.

Never touched: OpenCode's servers, Curator itself, and anything a person started with ``docker exec``.
"""

from __future__ import annotations

import contextlib
import logging
import os
import re
import signal
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

log = logging.getLogger("curator.leftovers")

TIMEOUT_GRACE_S = 30.0
IDLE_FOLDER_AGE_S = 120.0
ORPHAN_AGE_S = 1800.0
ORPHAN_BUSY_SHARE = 0.5
_UNITS = {"": 1.0, "s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}


@dataclass(frozen=True)
class Process:
    pid: int
    ppid: int
    age_s: float
    cpu_s: float
    cwd: str
    argv: tuple[str, ...]


def timeout_limit(argv: Sequence[str]) -> float | None:
    """The seconds a ``timeout`` command allows, or None when it is another command or has no limit."""
    if not argv or os.path.basename(argv[0]) != "timeout":
        return None
    words = iter(argv[1:])
    for word in words:
        if word in ("-k", "--kill-after", "-s", "--signal"):
            next(words, None)
        elif not word.startswith("-"):
            found = re.fullmatch(r"(\d+(?:\.\d+)?)([smhd]?)", word)
            return (float(found[1]) * _UNITS[found[2]]) or None if found else None
    return None


def read_processes(proc: Path = Path("/proc")) -> list[Process]:
    """Every process this one may look at. One that ends while being read is left out."""
    ticks = os.sysconf("SC_CLK_TCK")
    try:
        uptime = float((proc / "uptime").read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return []
    found = []
    for folder in proc.iterdir():
        if not folder.name.isdigit():
            continue
        with contextlib.suppress(OSError, ValueError, IndexError):
            # The name is in brackets and may hold spaces, so count from the last bracket.
            stat = (folder / "stat").read_text().rsplit(")", 1)[1].split()
            argv = tuple(a.decode("utf-8", "replace") for a in (folder / "cmdline").read_bytes().split(b"\0") if a)
            found.append(Process(
                pid=int(folder.name), ppid=int(stat[1]), age_s=max(0.0, uptime - int(stat[19]) / ticks),
                cpu_s=(int(stat[11]) + int(stat[12])) / ticks, cwd=os.readlink(folder / "cwd"), argv=argv,
            ))
    return found


def _is_server(process: Process) -> bool:
    return "serve" in process.argv[1:4] and any("opencode" in word for word in process.argv[:3])


def _inside(path: str, folder: str) -> bool:
    return path == folder or path.startswith(folder.rstrip("/") + "/")


def find_leftovers(
    processes: Iterable[Process], *, roots: Sequence[str], busy_folders: Sequence[str], own_pid: int,
) -> dict[int, str]:
    """The processes to end, each with the reason. ``busy_folders`` are the folders of jobs that are not over."""
    by_pid = {p.pid: p for p in processes}
    children: dict[int, list[int]] = {}
    for p in by_pid.values():
        children.setdefault(p.ppid, []).append(p.pid)

    kept = {1, own_pid}
    up = by_pid.get(own_pid)
    while up is not None and up.ppid not in kept:
        kept.add(up.ppid)
        up = by_pid.get(up.ppid)
    kept |= {p.pid for p in by_pid.values() if _is_server(p)}

    def started_by(p: Process) -> set[int]:
        """The numbers of the process and everything above it, 0 included when it has no parent here."""
        line = set()
        while p.pid not in line:
            line.add(p.pid)
            if p.ppid not in by_pid:
                line.add(p.ppid)
                break
            p = by_pid[p.ppid]
        return line

    found: dict[int, str] = {}

    def mark(pid: int, reason: str) -> None:
        if pid in kept or pid in found:
            return
        found[pid] = reason
        for child in children.get(pid, ()):
            mark(child, reason)

    for p in by_pid.values():
        if p.pid in kept or not any(_inside(p.cwd, r) for r in roots):
            continue
        line = started_by(p)
        if 0 in line and 1 not in line:
            continue  # a person's own ``docker exec``
        limit = timeout_limit(p.argv)
        if limit is not None and p.age_s > limit + TIMEOUT_GRACE_S:
            mark(p.pid, "outlived its own time limit")
        elif own_pid not in line and p.age_s > IDLE_FOLDER_AGE_S and not any(_inside(p.cwd, f) for f in busy_folders):
            mark(p.pid, "its job is over")
        elif p.ppid == 1 and p.age_s > ORPHAN_AGE_S and p.cpu_s > p.age_s * ORPHAN_BUSY_SHARE:
            mark(p.pid, "left behind and still using the processor")
    return found


def stop_leftovers(roots: Sequence[str], busy_folders: Sequence[str]) -> list[dict[str, Any]]:
    """End the leftovers now. SIGKILL, because these already ignored being asked."""
    if not roots:
        return []
    before = {p.pid: p for p in read_processes()}
    stopped = []
    for pid, reason in find_leftovers(before.values(), roots=roots, busy_folders=busy_folders, own_pid=os.getpid()).items():
        now = next((p for p in read_processes_of(pid)), None)
        if now is None or now.argv != before[pid].argv:
            continue  # ended meanwhile, or the number now belongs to another process
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.kill(pid, signal.SIGKILL)
            stopped.append({"pid": pid, "reason": reason, "folder": now.cwd, "cpu_s": round(now.cpu_s),
                            "command": " ".join(now.argv)[:160]})
    if stopped:
        log.warning("curator stopped %d leftover processes: %s", len(stopped), stopped[:10])
    return stopped


def read_processes_of(pid: int, proc: Path = Path("/proc")) -> list[Process]:
    return [p for p in read_processes(proc) if p.pid == pid]


def busy_folders(store: Any, over: Iterable[str]) -> list[str]:
    """The folders of the jobs that are not over. One awaiting review is not: a reviewer may be working there."""
    states = sorted(set(over) - {"awaiting_review"})
    marks = ", ".join("?" for _ in states)
    rows = store.fetchall(f"SELECT DISTINCT worktree FROM jobs WHERE state NOT IN ({marks})", states)
    return [str(r["worktree"]) for r in rows if r["worktree"]]


def sweep_loop(stop: Any, sweep: Any, interval_s: float = 30.0) -> None:
    """Its own thread, so a slow look at the jobs never delays it."""
    while not stop.wait(interval_s):
        started = time.monotonic()
        try:
            sweep()
        except Exception:
            log.exception("looking for leftover processes failed")
        if time.monotonic() - started > interval_s:
            log.warning("looking for leftover processes took %.0f s", time.monotonic() - started)
