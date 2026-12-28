"""Merged work goes live: when GitHub is clean, the newest base is deployed and its logs are read.

One pass per repository looks at the newest commit of the base branch. Every check that belongs to it must be
green; then the operator's command puts that commit live and reads the logs. All merges in it go live together.

The command comes only from the environment (``CURATOR_DEPLOY_<OWNER>_<NAME>``), never from a repository, a job or
a model; without it the step is off for that repository. It gets the commit as its last word and ends with 0 (live,
no new faults), ``NEW_FAULTS`` (live, but the logs show faults that were not there before) or anything else (not live).

A red base and new faults in the logs become one ordinary job of their own. No merged job is blamed for them, and
no second repair starts while one is open.
"""
from __future__ import annotations

import json
import logging
import os
import re
import shlex
import subprocess
import time
from collections.abc import Callable
from typing import Any

from .landing import _repository, push_address, read_github, repositories
from .store import Store, utc_now_iso

log = logging.getLogger("curator.going_live")

#: One look is one request; without signing in GitHub allows 60 an hour for everything.
LOOK_S = 420.0
#: Workflows appear a little after the push.
SETTLE_S = 150.0
DEPLOY_TIMEOUT_S = 2400.0
#: A deploy that failed is tried again this often, this far apart; then a person is told.
TRIES, AGAIN_S = 3, 600.0
NEW_FAULTS = 3
#: So many repairs in a row for the same kind of fault; when it is still there, a person is told.
REPAIRS = 2
#: Checks that have no result after this long are told to a person.
TOO_LONG_S = 4 * 3600.0
_RED = ("failure", "timed_out", "startup_failure", "action_required", "stale")
_OVER = ("done", "cancelled", "failed", "rejected")

Run = Callable[[list[str], float], tuple[int, str]]
Repair = Callable[[str, str, str, str, str], str]


def deploy_command(repo: str) -> list[str]:
    return shlex.split(os.environ.get("CURATOR_DEPLOY_" + re.sub(r"\W", "_", repo).upper(), ""))


def run_command(command: list[str], timeout: float) -> tuple[int, str]:
    done = subprocess.run(command, capture_output=True, text=True, errors="replace", timeout=timeout, stdin=subprocess.DEVNULL)
    return done.returncode, done.stdout + done.stderr


def newest_commit(repo: str, base: str) -> str:
    done = subprocess.run(["git", "ls-remote", push_address(repo), f"refs/heads/{base}"], capture_output=True, text=True, errors="replace", timeout=60)
    return done.stdout.split("\t")[0].strip()


def folder_of(store: Store, repo: str) -> str:
    """Any folder on this machine that belongs to the repository."""
    for row in store.fetchall("SELECT DISTINCT worktree FROM jobs WHERE worktree<>'' ORDER BY rowid DESC"):
        if os.path.exists(os.path.join(row["worktree"], ".git")) and _repository(row["worktree"]) == repo:
            return str(row["worktree"])
    raise RuntimeError(f"no folder of {repo} on this machine")


def judge(runs: list[dict[str, Any]], base: str, head: str) -> tuple[str, list[dict[str, Any]]]:
    """("green" | "pending" | "red", the red runs) for the commit.

    A workflow counts with its run for exactly this commit, on whatever branch: work that lands is checked before it
    is pushed. One that did not run for it (its paths did not change) counts with its newest run on the base branch.
    """
    own: dict[str, list[dict[str, Any]]] = dict()
    newest: dict[str, dict[str, Any]] = dict()
    for run in sorted(runs, key=lambda one: str(one.get("created_at") or ""), reverse=True):
        if run.get("event") in ("pull_request", "workflow_dispatch"):
            continue
        name = str(run.get("name") or "")
        if run.get("head_sha") == head:
            own.setdefault(name, []).append(run)
        if run.get("head_branch") == base and (
            run.get("head_sha") == head or run.get("conclusion") != "cancelled"
        ):
            newest.setdefault(name, run)
    if not own:
        return "pending", []
    red, pending = [], False
    for name in sorted(set(own) | set(newest)):
        mine = own.get(name) or [newest[name]]
        if any(run.get("conclusion") == "success" for run in mine):
            continue
        broken = [run for run in mine if run.get("conclusion") in _RED]
        if broken:
            red.append(broken[0])
        elif any(run.get("conclusion") not in ("skipped", "neutral") for run in mine):
            pending = True  # still running, or cancelled because a newer commit came
    return ("red" if red else "pending" if pending else "green"), red


class GoingLive:
    def __init__(self, store: Store, repair: Repair, tell: Callable[[str, str], None], *,
                 fetch: Callable[[str], Any] = read_github, run: Run = run_command,
                 head: Callable[[str, str], str] = newest_commit, now: Callable[[], float] = time.time) -> None:
        self.store, self.repair, self.tell = store, repair, tell
        self.fetch, self.run, self.head, self.now = fetch, run, head, now
        self._parts: dict[Any, bool] = dict()
        self.busy = ""  # the repository that is going live now: nothing is merged there meanwhile

    def tick(self) -> None:
        for repo, base in repositories().items():
            command = deploy_command(repo)
            seen = self._seen(repo)
            if not command or self.now() < float(seen.get("next") or 0):
                continue
            seen["next"] = self.now() + LOOK_S
            self._remember(repo, seen)
            try:
                self._look(repo, base, command, seen)
            except Exception as exc:  # the network or GitHub: looked at again on the next pass
                log.warning("going live of %s: %s", repo, str(exc)[:300])

    def _look(self, repo: str, base: str, command: list[str], seen: dict[str, Any]) -> None:
        head = self.head(repo, base)
        if not head or head == seen.get("live"):
            return
        if head != seen.get("head"):
            seen.update(head=head, since=self.now(), tries=0)
            self._remember(repo, seen)
        if self.now() - float(seen["since"]) < SETTLE_S:
            return
        # Asked by branch and by commit: the newest runs of all branches together reach back only some hours.
        runs = [run for part in (f"branch={base}", f"head_sha={head}")
                for run in self.fetch(f"/repos/{repo}/actions/runs?{part}&per_page=100").get("workflow_runs") or []]
        verdict, red = judge([one for one in runs if not self._left_out_a_part(repo, one, head)], base, head)
        if verdict == "red":
            return self._repair_once(repo, base, head, seen, "checks", f"Make the checks of {base} green again", self._red_points(repo, red))
        if verdict == "pending":
            if self.now() - float(seen["since"]) > TOO_LONG_S and seen.get("told") != head:
                seen["told"] = head
                self._remember(repo, seen)
                self.tell(repo, f"the checks of {head[:9]} on {base} do not finish, so nothing goes live")
            return
        seen["repairs_checks"] = 0
        if int(seen["tries"]) >= TRIES:
            return
        self._deploy(repo, base, head, command, seen)

    def _left_out_a_part(self, repo: str, run: dict[str, Any], head: str) -> bool:
        """Work that leaves the pages alone lands without the browser tests. Such a run is green but says nothing
        about them, so it must not hide that they are red on the base."""
        if run.get("head_sha") != head or run.get("conclusion") != "success" or not str(run.get("head_branch")).startswith("land/"):
            return False
        if run["id"] not in self._parts:
            jobs = self.fetch(f"/repos/{repo}/actions/runs/{run['id']}/jobs?per_page=100").get("jobs") or []
            self._parts[run["id"]] = any(job.get("conclusion") == "skipped" for job in jobs)
        return self._parts[run["id"]]

    def _deploy(self, repo: str, base: str, head: str, command: list[str], seen: dict[str, Any]) -> None:
        # Hold busy before snapshotting merged jobs so Landing._push cannot
        # merge a newer job into the list that was not yet included in head.
        self.busy = repo
        try:
            jobs = [str(row["job_id"]) for row in self.store.fetchall(
                "SELECT l.job_id FROM landings l LEFT JOIN going_live g ON g.job_id=l.job_id"
                " WHERE l.state='merged' AND l.repo=? AND g.job_id IS NULL", (repo,))]
            # Counted first: the deploy of Curator itself may end this process.
            seen["tries"] = int(seen["tries"]) + 1
            self._remember(repo, seen)
            log.info("going live of %s: %s, try %d", repo, head[:9], seen["tries"])
            try:
                code, said = self.run([*command, head], DEPLOY_TIMEOUT_S)
            except Exception as exc:
                code, said = 1, str(exc)
        finally:
            self.busy = ""
        lines = [_clean(line) for line in said.splitlines() if line.strip()]
        if code not in (0, NEW_FAULTS):
            why = "; ".join([line for line in lines if "[FAIL]" in line][-3:] or lines[-3:])[:600]
            log.warning("going live of %s failed: %s", repo, why)
            seen["next"], seen["why"] = self.now() + AGAIN_S, why
            self._remember(repo, seen)
            if seen["tries"] >= TRIES:
                self.tell(repo, f"{head[:9]} could not be put live, {TRIES} times: {why}")
            return
        seen.update(live=head, live_at=utc_now_iso(), why="")
        self._remember(repo, seen)
        for job_id in jobs:
            self.store.execute("INSERT OR IGNORE INTO going_live (job_id, repo, sha, live_at) VALUES (?,?,?,?)",
                               (job_id, repo, head, utc_now_iso()))
            self.store.append_event(job_id, "LIVE", dict(sha=head, new_faults=code == NEW_FAULTS))
        if code == NEW_FAULTS:
            faults = sorted({one for line in lines if line.startswith("NEW FAULT") and (one := outline(line))})[:12]
            if faults:
                self._repair_once(repo, base, head, seen, "faults", "Repair new faults in the logs since the last deploy",
                                  ["These faults were not in the logs before the deploy (service, level, where; the text itself is"
                                   " private and left out):\n" + "\n".join(faults)])
            else:
                self.tell(repo, f"new log faults after {head[:9]} had no named error or file to open a repair job")
        elif seen.get("repairs_faults"):
            seen["repairs_faults"] = 0
            self._remember(repo, seen)

    # Repairs ------------------------------------------------------------------

    def _repair_once(self, repo: str, base: str, head: str, seen: dict[str, Any], kind: str, title: str, points: list[str]) -> None:
        repaired_key = f"repaired_{kind}"
        if seen.get(repaired_key) == head:
            return
        open_one = self.store.fetchone("SELECT state FROM jobs WHERE id=?", (seen.get("repair_job") or "",))
        if open_one and (open_one["state"] not in _OVER or self._lands(str(seen["repair_job"]))):
            return
        done = int(seen.get("repairs_" + kind) or 0)
        if done >= REPAIRS:
            seen[repaired_key] = head
            seen["repaired"] = head
            self._remember(repo, seen)
            if done == REPAIRS:
                seen["repairs_" + kind] = done + 1
                self._remember(repo, seen)
                self.tell(repo, f"{title}: {REPAIRS} repairs in a row did not help")
            return
        seen["repairs_" + kind] = done + 1
        brief = (
            f"# {title}\n\nSeen on {base} at {head[:9]}.\n\n"
            + "\n".join(f"{number}. {point}" for number, point in enumerate(points[:3], 1))
            + "\n\nFind the cause in the code, see the named test fail, repair the cause and see it pass on every screen size it"
            " names. Never remove, skip or loosen a test or a feature to make it green. Commit on this branch.\n")
        seen["repair_job"] = self.repair(repo, base, head, title, brief)
        seen[repaired_key] = head
        seen["repaired"] = head
        self._remember(repo, seen)

    def _lands(self, job_id: str) -> bool:
        row = self.store.fetchone("SELECT state FROM landings WHERE job_id=?", (job_id,))
        return bool(row and row["state"] not in ("merged", "taken back", "reviewed again", "not here"))

    def _red_points(self, repo: str, red: list[dict[str, Any]]) -> list[str]:
        """What failed, by the name of the test: the notes the checks write beside the run."""
        points = []
        for run in red[:3]:
            found: list[str] = []
            try:
                jobs = self.fetch(f"/repos/{repo}/actions/runs/{run['id']}/jobs?per_page=100").get("jobs") or []
                for job in [one for one in jobs if one.get("conclusion") in _RED][:5]:
                    for note in self.fetch(f"/repos/{repo}/check-runs/{job['id']}/annotations") or []:
                        text = f"{note.get('path')}:{note.get('start_line')} {note.get('title') or ''} {str(note.get('message'))[:400]}"
                        if note.get("annotation_level") == "failure" and "exit code" not in text and text not in found:
                            found.append(text)
            except Exception as exc:
                log.info("no details for a red check: %s", str(exc)[:200])
            points.append(f"The check \"{run.get('name')}\" is red: {run.get('html_url')}\n" + "\n".join(found[:12]))
        return points

    # Memory -------------------------------------------------------------------

    def _seen(self, repo: str) -> dict[str, Any]:
        return dict(json.loads(self.store.maintenance_get("going_live:" + repo) or "[]"))

    def _remember(self, repo: str, seen: dict[str, Any]) -> None:
        self.store.maintenance_set("going_live:" + repo, json.dumps(seen), utc_now_iso())


def outline(line: str) -> str:
    """A log line without what people wrote in it: a model on the internet may read the brief.

    Returns '' when nothing actionable (level, error type, file or module) remains after the service name.
    """
    service = re.match(r"NEW FAULT ([\w.-]+)", line)
    parts = re.findall(r"\b(?:ERROR|CRITICAL|WARNING)\b|\b[A-Z]\w*(?:Error|Exception|Timeout)\b|\b[\w/]+\.py\b(?::\d+)?|(?<![@\w./])(?:services|curator)(?:\.[a-z_]+)+", line[service.end():] if service else line)
    if not parts:
        return ""
    return " ".join([service[1] + ":" if service else "", *dict.fromkeys(parts)]).strip()


def _clean(line: str) -> str:
    from .api import _redact_line

    return _redact_line(line)
