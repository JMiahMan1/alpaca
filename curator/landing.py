r"""Approved work lands by itself: merged with the base branch, checked by CI, then pushed.

    waiting -> checks -> merged
                  \-> sent back (conflict, or red twice)  \-> needs a person

It pushes with the SSH key that Curator already uses for branches; no token is needed. The work
merged with the newest base goes to ``land/<job id>``, where CI checks exactly the commit that
would become the base branch. Only that green commit is pushed there, and never by force: when
the base moved on in the meantime, the merge and the checks start again. One job at a time per
repository, because a push to the base stops the checks that still run there.

A job that was sent back and finishes without a new commit is not finished: it goes back again with
the same points, whatever its review said, and a person looks at it after the third time.

Off unless ``CURATOR_LANDING`` names a repository and its base: ``owner/name:branch, ...``.
Workflow files never land by themselves: they decide what "green" means.
"""
from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import tempfile
import threading
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .store import Store, utc_now_iso

log = logging.getLogger("curator.landing")

#: Between two looks at the checks. Reading them without a token is limited to 60 calls an hour.
LOOK_S = 180.0
#: A workflow may appear a little after the push; green before this is not yet all.
SETTLE_S = 90.0
NO_CHECKS_S = 900.0
#: The base branch's run is waited on for at most this long before the work goes on without it.
BASE_WAIT_S = 45 * 60.0
TOO_LONG_S = 3 * 3600.0
_RED = {"failure", "timed_out", "cancelled", "action_required", "startup_failure", "stale"}
_AGAINST = ("rejected", "ai_issues_found", "sent_back", "needs_fixes")
_FINISHED = ("accepted_with_fixes", "committed_and_pushed")
_PROTECTED = ".github/workflows/"
#: The same commit goes back this often; then a person looks at it.
SAME_WORK_BACK = 3

_UNCHANGED = ", and nothing was changed since"

Fetch = Callable[[str], Any]
SendBack = Callable[[dict[str, Any], str, list[str]], None]


def repositories() -> dict[str, str]:
    """{"owner/name": base branch}, from the environment."""
    found = {}
    for entry in os.environ.get("CURATOR_LANDING", "").split(","):
        name, _, base = entry.strip().partition(":")
        if name.count("/") == 1 and base:
            found[name] = base
    return found


def read_github(path: str) -> Any:
    request = urllib.request.Request("https://api.github.com" + path, headers={"Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(request, timeout=30) as answer:
        return json.load(answer)


def push_address(repo: str) -> str:
    return f"git@github.com:{repo}.git"


def git(folder: str, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=folder, capture_output=True, text=True, errors="replace", timeout=300)
    if done.returncode:
        raise GitError((done.stderr or done.stdout).strip()[-1500:])
    return done.stdout.strip()


class GitError(RuntimeError):
    pass


#: A push nobody answered is sent once more before a person is asked.
_SENT_AGAIN = "no checks started for it, sent once more"

#: Approved, and not on the base branch yet.
_ON_THE_WAY = ("waiting", "checks", "needs a person", "reviewed again")


class Landing:
    def __init__(self, store: Store, send_back: SendBack, needs_person: Callable[[str, str], None],
                 *, fetch: Fetch = read_github, address: Callable[[str], str] = push_address,
                 now: Callable[[], float] = time.time) -> None:
        self.store, self.send_back, self.needs_person = store, send_back, needs_person
        self.fetch, self.address, self.now = fetch, address, now
        self._busy = threading.Lock()  # nobody can take work back while it is being pushed

    # What to land ---------------------------------------------------------

    def approve(self, job_id: str, sha: str) -> None:
        """Queue exactly this commit. The same commit is never queued twice."""
        self.store.execute(
            "INSERT INTO landings (job_id, sha, state, queued_at, updated_at) VALUES (?,?,'waiting',?,?)"
            " ON CONFLICT(job_id) DO UPDATE SET sha=excluded.sha, state='waiting', detail='', tries=0,"
            " queued_at=excluded.queued_at, updated_at=excluded.updated_at WHERE landings.sha<>excluded.sha",
            (job_id, sha, utc_now_iso(), utc_now_iso()),
        )

    def on_the_way(self, job_id: str) -> str:
        """In which state the approved work waits to be merged; empty when it is merged or was never queued."""
        row = self.store.fetchone("SELECT state FROM landings WHERE job_id=?", (job_id,)) or {}
        return str(row.get("state") or "") if row.get("state") in _ON_THE_WAY else ""

    def take_back(self, job_id: str) -> bool:
        """A person changed their mind: approved work that is not merged yet does not land. False: it is too late."""
        with self._busy:
            row = self.store.fetchone("SELECT * FROM landings WHERE job_id=?", (job_id,))
            if not row or row["state"] not in _ON_THE_WAY:
                return False
            if row.get("merged_sha"):
                self._remove_branch(row, self._folder(row))
            self._set(row, "taken back", "a person took the approval back")
            return True

    def _find_approved(self) -> None:
        """Work that Curator's own review approved since landing was switched on."""
        since = self.store.maintenance_get("landing_since")
        if not since:
            self.store.maintenance_set("landing_since", utc_now_iso())
            return
        for row in self.store.fetchall(
            "SELECT r.job_id, r.diff_sha FROM reviews r WHERE r.decision='ai_reviewed_committed' AND r.created_at>?"
            " AND r.diff_sha<>'' AND r.round=(SELECT MAX(x.round) FROM reviews x WHERE x.job_id=r.job_id)"
            " ORDER BY r.created_at", (since,),
        ):
            self.approve(str(row["job_id"]), str(row["diff_sha"]))
        self._find_unchanged()

    def _find_unchanged(self) -> None:
        """A job that was sent back and finished without a new commit did not do the work, whatever its review said.

        The same commit is never landed twice, so without this it would stay "done" for ever and never land.
        """
        for row in self.store.fetchall(
            "SELECT l.*, r.round AS approved_round FROM landings l JOIN jobs j ON j.id=l.job_id AND j.state='done'"
            " JOIN reviews r ON r.job_id=l.job_id AND r.diff_sha=l.sha AND r.decision='ai_reviewed_committed'"
            " AND r.round=(SELECT MAX(x.round) FROM reviews x WHERE x.job_id=l.job_id) WHERE l.state='sent back'"
        ):
            before = [event for event in self._events(row["job_id"])
                      if event.get("state") == "sent back" and event.get("sha") == row["sha"]]
            if not before or int(before[-1].get("round") or 0) >= int(row["approved_round"]):
                continue
            if len(before) >= SAME_WORK_BACK:
                self._stop(row, f"it was sent back {len(before)} times and nothing was changed: {row['detail']}")
                continue
            points = before[-1].get("points") or [f"The merge was stopped: {row['detail']}. Find the cause and repair it."]
            unchanged = "You finished without a new commit, so this is still open. Repair it and commit the change. "
            why = row["detail"].removesuffix(_UNCHANGED) + _UNCHANGED
            self._back({**row, "merged_sha": ""}, why, [unchanged + point.removeprefix(unchanged) for point in points])

    def _events(self, job_id: str) -> list[dict[str, Any]]:
        return [json.loads(row["payload_json"]) for row in self.store.fetchall(
            "SELECT payload_json FROM job_events WHERE job_id=? AND type='LANDING' ORDER BY sequence", (job_id,))]

    # One pass ---------------------------------------------------------------

    def tick(self) -> None:
        repos = repositories()
        if not repos:
            return
        self._find_approved()
        busy = set()
        for row in self.store.fetchall("SELECT * FROM landings WHERE state='checks'"):
            busy.add(row["repo"])
            self._guarded(row, self._look)
        for row in self.store.fetchall("SELECT * FROM landings WHERE state='waiting' ORDER BY queued_at"):
            folder = self._folder(row)
            repo = _repository(folder) if folder else ""
            if repo not in repos:
                self._set(row, "not here", "the repository is not set up for landing" if folder else "the folder is gone")
            elif repo not in busy:
                busy.add(repo)
                self._guarded({**row, "repo": repo, "base": repos[repo]}, self._merge)

    def _guarded(self, row: dict[str, Any], step: Callable[[dict[str, Any]], None]) -> None:
        try:
            with self._busy:
                now = self.store.fetchone("SELECT state FROM landings WHERE job_id=?", (row["job_id"],)) or {}
                if now.get("state") == row["state"]:  # not taken back since the list was read
                    step(row)
        except Exception as exc:  # the network or GitHub: looked at again on the next pass
            log.warning("landing of %s: %s", row["job_id"], str(exc)[:300])

    def _merge(self, row: dict[str, Any]) -> None:
        folder, repo, base, sha = self._folder(row), row["repo"], row["base"], row["sha"]
        if against := self._changed(row, folder):
            return self._set(row, "reviewed again", against)
        address, ref = self.address(repo), "refs/landing/" + base
        git(folder, "fetch", "-q", "--no-tags", address, f"+refs/heads/{base}:{ref}")
        base_sha = git(folder, "rev-parse", ref)
        changed = git(folder, "diff", "--name-only", f"{base_sha}...{sha}").splitlines()
        if not changed:
            return self._done(row, base_sha, "it was already there")
        if any(name.startswith(_PROTECTED) for name in changed):
            return self._stop(row, "it changes the checks themselves (.github/workflows): please look at it and merge it")
        with tempfile.TemporaryDirectory(prefix="landing-") as room:
            place = str(Path(room) / "work")
            git(folder, "worktree", "add", "-q", "--detach", place, base_sha)
            try:
                try:
                    git(place, "merge", "-q", "--no-ff", "-m", self._message(row), sha)
                except GitError:
                    clashing = git(place, "diff", "--name-only", "--diff-filter=U").splitlines()
                    if not clashing:
                        raise
                    points = [f"Merge the newest origin/{base} into this branch and resolve the conflicts in: "
                              + ", ".join(clashing[:20]) + ". Keep what both sides do."]
                    return self._back(row, f"it clashes with the newest {base}", points)
                merged = git(place, "rev-parse", "HEAD")
            finally:
                git(folder, "worktree", "remove", "--force", place)
        # A second try has the same files as the first. Pushed over it, GitHub finds nothing changed and, with
        # checks that ask for certain paths, starts none. So the branch goes first and comes as a new one.
        if git(folder, "ls-remote", address, f"refs/heads/{self._branch(row)}"):
            git(folder, "push", "-q", address, f":refs/heads/{self._branch(row)}")
        git(folder, "push", "-q", address, f"{merged}:refs/heads/{self._branch(row)}")
        self._set(row, "checks", "the checks are running", repo=repo, base=base, base_sha=base_sha, merged_sha=merged,
                  pushed_at=self.now(), looked_at=self.now())

    def _look(self, row: dict[str, Any]) -> None:
        if self.now() - float(row["looked_at"] or 0) < LOOK_S:
            return
        self.store.execute("UPDATE landings SET looked_at=? WHERE job_id=?", (self.now(), row["job_id"]))
        if self._not_any_more(row):  # its checks are of no use now, and others wait for this place
            return
        age, repo = self.now() - float(row["pushed_at"] or 0), row["repo"]
        runs = self._runs(repo, row["merged_sha"])
        red = [run for run in runs if run.get("conclusion") in _RED]
        merge_note = ""
        if red:
            if not row["tries"]:
                # Once more on the newest base: a test that fails now and then is not this work's fault.
                self.store.execute("UPDATE landings SET tries=1 WHERE job_id=?", (row["job_id"],))
                return self._set(row, "waiting", "the checks failed once and run again")
            # A check that is red on the base branch too is not this job's fault: it is left out and
            # the merge goes on as if it had passed. A check whose base run is missing, or still
            # running (at most 45 minutes), is this job's to fix. Only the text is limited to three.
            base_runs = {str(run.get("name") or ""): run for run in self._runs(repo, str(row["base_sha"] or ""))}
            here_red: list[dict[str, Any]] = []
            base_red: list[str] = []
            waiting: list[str] = []
            for run in red:
                name = str(run.get("name") or "")
                base_run = base_runs.get(name)
                if base_run and base_run.get("status") != "completed" and age < BASE_WAIT_S:
                    waiting.append(name)
                    continue
                if base_run and base_run.get("conclusion") in _RED:
                    base_red.append(name)
                    continue
                here_red.append(run)
            if waiting:
                # The base branch's run is not finished: stay in "checks". After 45 minutes
                # the work goes on without it, which here means the red check is this job's.
                return
            if not here_red:
                # Every red check is already red on the base: go on as if it had passed.
                merge_note = "already red on the base: " + ", ".join(base_red[:3])
            else:
                points = [self._why(repo, run) for run in here_red[:3]]
                return self._back(row, "the checks failed twice", points)
        if not runs and age > NO_CHECKS_S:
            if any(event.get("sha") == row["sha"] and event.get("detail") == _SENT_AGAIN for event in self._events(row["job_id"])):
                return self._stop(row, "no checks started for it, twice")
            return self._set(row, "waiting", _SENT_AGAIN)
        if not runs or any(run.get("status") != "completed" for run in runs):
            return self._stop(row, "its checks do not finish") if age > TOO_LONG_S else None
        if age < SETTLE_S:
            return None
        self._push(row, merge_note)
        return None

    def _push(self, row: dict[str, Any], note: str = "") -> None:
        folder, base = self._folder(row), row["base"]
        if self._not_any_more(row):
            return None
        address = self.address(row["repo"])
        current = git(folder, "ls-remote", address, f"refs/heads/{base}").split("\t")[0]
        if current != row["base_sha"]:
            return self._set(row, "waiting", f"{base} moved on, merged and checked again")
        if any(run.get("status") != "completed" for run in self._runs(row["repo"], current)):
            return None  # A push now would stop the checks of the base branch.
        # Without force: if somebody was faster, this is refused and the next pass starts again.
        git(folder, "push", "-q", address, f"{row['merged_sha']}:refs/heads/{base}")
        return self._done(row, row["merged_sha"], f"on {base}, {note}" if note else f"on {base}")

    # Helpers ------------------------------------------------------------------

    def _runs(self, repo: str, sha: str) -> list[dict[str, Any]]:
        return list(self.fetch(f"/repos/{repo}/commits/{sha}/check-runs?per_page=100").get("check_runs") or [])

    def _why(self, repo: str, run: dict[str, Any]) -> str:
        name = str(run.get("name") or "a check")
        msg = f'The check "{name}" fails on this work merged with the newest base.'

        # Read the check's log: failing test names and the last 60 lines.
        output = ""
        try:
            full = self.fetch(f"/repos/{repo}/check-runs/{run['id']}") or {}
            out = full.get("output") or {}
            output = str(out.get("text") or "")
        except Exception as exc:
            log.info("no log for a failed check %s: %s", name, str(exc)[:200])
        if output:
            failing: list[str] = []
            for line in output.splitlines():
                upper = line.upper()
                if "FAILED" in upper:
                    for token in line.split():
                        if "::" in token or (token.endswith(".py") and "FAILED" in upper):
                            if token.strip() not in failing:
                                failing.append(token.strip())
                            break
            if failing:
                msg += f" Failing tests: {', '.join(failing[:10])}."
            tail = "\n".join(output.splitlines()[-60:])
            if tail:
                msg += f" Last lines of the check log: {tail}"
        else:
            log.info("no log for a failed check: %s", name)

        # Also include failure annotations.
        try:
            lines = []
            for note in self.fetch(f"/repos/{repo}/check-runs/{run['id']}/annotations") or []:
                if note.get("annotation_level") == "failure" and len(lines) < 6:
                    lines.append(f"{note.get('path')}:{note.get('start_line')} {str(note.get('message'))[:600]}")
            if lines:
                msg += " " + " | ".join(lines)
            else:
                log.info("no failure details for a failed check: %s", name)
        except Exception as exc:  # the network or GitHub: looked at again on the next pass
            log.info("no failure details for a failed check %s: %s", name, str(exc)[:200])
        msg += " Find out why with the project's own tests and repair the cause, not the test."
        return msg

    def _folder(self, row: dict[str, Any]) -> str:
        job = self.store.fetchone("SELECT worktree FROM jobs WHERE id=?", (row["job_id"],)) or {}
        folder = str(job.get("worktree") or "")
        return folder if folder and Path(folder, ".git").exists() else ""

    def _changed(self, row: dict[str, Any], folder: str) -> str:
        """Why the approval no longer holds; empty when it does."""
        latest = self.store.fetchone(
            "SELECT decision FROM reviews WHERE job_id=? ORDER BY round DESC LIMIT 1", (row["job_id"],)
        )
        if latest and latest["decision"] in _AGAINST:
            return "a later review found something"
        if latest and latest["decision"] in _FINISHED:
            return "a person finished it"
        if not folder:
            return "the folder is gone"
        return "" if git(folder, "rev-parse", "HEAD") == row["sha"] else "the work went on after the review"

    def _not_any_more(self, row: dict[str, Any]) -> bool:
        folder = self._folder(row)
        against = self._changed(row, folder)
        if against:
            self._remove_branch(row, folder)
            self._set(row, "reviewed again", against)
        return bool(against)

    def _message(self, row: dict[str, Any]) -> str:
        job = self.store.fetchone("SELECT * FROM jobs WHERE id=?", (row["job_id"],)) or {}
        title = re.sub(r"\s+", " ", str(job.get("title") or "approved work")).strip()[:100]
        return f"Merge: {title}\n\nReviewed, checked and merged by Curator, {row['job_id']}."

    def _branch(self, row: dict[str, Any]) -> str:
        return f"land/{row['job_id']}"

    def _remove_branch(self, row: dict[str, Any], folder: str) -> None:
        try:
            with tempfile.TemporaryDirectory() as empty:
                if not folder:  # taken back or finished, and the job's own folder is cleaned up already
                    folder = empty
                    git(folder, "init", "-q")
                git(folder, "push", "-q", self.address(row["repo"]), f":refs/heads/{self._branch(row)}")
        except (GitError, OSError) as exc:
            log.info("land branch of %s stays: %s", row["job_id"], str(exc)[:200])

    def _set(self, row: dict[str, Any], state: str, detail: str, note: dict[str, Any] | None = None, **more: Any) -> None:
        columns = {"state": state, "detail": detail, "updated_at": utc_now_iso(), **more}
        self.store.execute(
            f"UPDATE landings SET {', '.join(name + '=?' for name in columns)} WHERE job_id=?",
            (*columns.values(), row["job_id"]),
        )
        self.store.append_event(row["job_id"], "LANDING", {"state": state, "detail": detail, "sha": row["sha"], **(note or {})})
        log.info("landing of %s: %s, %s", row["job_id"], state, detail)

    def _done(self, row: dict[str, Any], sha: str, detail: str) -> None:
        if row.get("merged_sha"):
            self._remove_branch(row, self._folder(row))
        self._set(row, "merged", detail, merged_sha=sha)

    def _back(self, row: dict[str, Any], why: str, points: list[str]) -> None:
        if row.get("merged_sha"):
            self._remove_branch(row, self._folder(row))
        latest = self.store.fetchone("SELECT MAX(round) AS n FROM reviews WHERE job_id=?", (row["job_id"],)) or {}
        self._set(row, "sent back", why, {"points": points, "round": latest.get("n") or 0})
        self.send_back(dict(self.store.fetchone("SELECT * FROM jobs WHERE id=?", (row["job_id"],)) or {}), why, points)

    def _stop(self, row: dict[str, Any], why: str) -> None:
        self._set(row, "needs a person", why)
        self.needs_person(row["job_id"], f"Approved, but it cannot land by itself: {why}")


def _repository(folder: str) -> str:
    """owner/name of the folder's origin."""
    found = re.search(r"[:/]([^/:]+/[^/]+?)(?:\.git)?/?$", git(folder, "remote", "get-url", "origin"))
    return found.group(1) if found else ""

