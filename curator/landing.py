r"""Approved work lands by itself: merged with the base branch, checked by CI, then pushed.

    waiting -> checks -> merged
                  \-> sent back (conflict, or red twice)  \-> needs a person

It pushes with the SSH key that Curator already uses for branches; no token is needed. The work
merged with the newest base goes to ``land/<base commit>``, where CI checks exactly the commit that
would become the base branch. Only that green commit is pushed there, and never by force: when
the base moved on in the meantime, the merge and the checks start again.

Everything that waits goes together, with one run of the checks. When they fail on something the
base does not have, nobody is blamed yet: the first half is tried alone, then the other, until one
piece of work fails by itself. Only that one goes back.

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
import shlex
import shutil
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
#: At most this many retries when each landing failure hits a different test
#: (disjoint flakes); a test that fails twice still sends the work back at once.
MAX_DISJOINT_RETRIES = 3
#: So many commits of the base are asked which tests fail there, newest first, when a run is missing.
BASE_COMMITS = 5
#: GitHub keeps ten notes of a kind per step: with ten there may be failures that nobody named.
NOTES_FULL = 10
#: So much approved work goes into one run of the checks.
TOGETHER = 8
#: Reading GitHub without signing in is limited to 60 calls an hour, and going live needs some of them.
CALLS_AN_HOUR = 30
_EXIT_CODE = re.compile(r"^Process completed with exit code \d+\.?$")

_UNCHANGED = ", and nothing was changed since"
_FAILED_TWICE = "the checks failed twice"
_CHECKED_ANEW = "the job found nothing to repair, so its checks run once more"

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


def _read_github_via_gh(cmd: list[str], path: str) -> Any | None:
    """Read a GitHub API path using an authenticated gh CLI command (local or over SSH)."""
    if not cmd or not path.startswith("/"):
        return None
    arg = shlex.quote(path) if Path(cmd[0]).name == "ssh" else path
    try:
        done = subprocess.run(
            [*cmd, "api", arg],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=30,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode != 0 or not done.stdout.strip():
        return None
    try:
        return json.loads(done.stdout)
    except ValueError:
        return None


def read_github(path: str) -> Any:
    """Read GitHub's REST API, preferring an authenticated gh CLI (5000 req/hr) before unauthenticated HTTPS (60 req/hr)."""
    gh_cmd_raw = os.environ.get("CURATOR_GH_CMD", "").strip()
    if gh_cmd_raw:
        via_cmd = _read_github_via_gh(shlex.split(gh_cmd_raw), path)
        if via_cmd is not None:
            return via_cmd
    gh_bin = shutil.which("gh")
    if gh_bin:
        via_local = _read_github_via_gh([gh_bin], path)
        if via_local is not None:
            return via_local
    headers = {"Accept": "application/vnd.github+json"}
    token = (
        os.environ.get("CURATOR_GITHUB_TOKEN", "").strip()
        or os.environ.get("GITHUB_TOKEN", "").strip()
        or os.environ.get("GH_TOKEN", "").strip()
    )
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request("https://api.github.com" + path, headers=headers)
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
    def __init__(self, store: Store, send_back: SendBack, needs_person: Callable[[str, str, bool], None],
                 *, fetch: Fetch = read_github, address: Callable[[str], str] = push_address,
                 now: Callable[[], float] = time.time) -> None:
        self.store, self.send_back, self.needs_person = store, send_back, needs_person
        self.fetch, self.address, self.now = fetch, address, now
        self._read: dict[Any, list[dict[str, Any]]] = {}
        self._calls: list[float] = []
        #: Is this repository going live now? Then its base stays where it is until that is done.
        self.on_hold: Callable[[str], bool] = lambda repo: False
        self._busy = threading.Lock()  # nobody can take work back while it is being pushed

    # What to land ---------------------------------------------------------

    def approve(self, job_id: str, sha: str) -> None:
        """Queue exactly this commit. The same commit is never queued twice."""
        with self._busy:
            existing = self.store.fetchone("SELECT * FROM landings WHERE job_id=?", (job_id,))
            if existing and existing["state"] == "checks" and str(existing["sha"] or "") != sha:
                self._apart(existing, self._together(existing))
            now_iso = utc_now_iso()
            self.store.execute(
                "INSERT INTO landings (job_id, sha, state, queued_at, updated_at) VALUES (?,?,'waiting',?,?)"
                " ON CONFLICT(job_id) DO UPDATE SET sha=excluded.sha, state='waiting', detail='', tries=0,"
                " merged_sha=NULL, base_sha=NULL, pushed_at=NULL, looked_at=NULL,"
                " queued_at=excluded.queued_at, updated_at=excluded.updated_at WHERE landings.sha<>excluded.sha",
                (job_id, sha, now_iso, now_iso),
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
            if row["state"] == "checks":
                self._apart(row, self._together(row))
            self._set(row, "taken back", "a person took the approval back", merged_sha="")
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
            if row["detail"].startswith(_FAILED_TWICE) and not any(
                    event.get("sha") == row["sha"] and event.get("detail") == _CHECKED_ANEW for event in self._events(row["job_id"])):
                # The job found nothing to repair. It may be right: the fault can be the base's, and gone by now.
                self._set(row, "waiting", _CHECKED_ANEW, tries=0, merged_sha="", queued_at=utc_now_iso())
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
        for row in self.store.fetchall("SELECT * FROM landings WHERE state='checks' ORDER BY queued_at"):
            if row["repo"] not in busy:
                busy.add(row["repo"])
                self._guarded(row, self._look)
        waiting: dict[str, list[dict[str, Any]]] = {}
        for row in self.store.fetchall("SELECT * FROM landings WHERE state='waiting' ORDER BY queued_at"):
            folder = self._folder(row)
            repo = _repository(folder) if folder else ""
            if repo not in repos:
                self._set(row, "not here", "the repository is not set up for landing" if folder else "the folder is gone")
            elif repo not in busy:
                waiting.setdefault(repo, []).append({**row, "repo": repo, "base": repos[repo]})
        for repo, rows in waiting.items():
            suspects = [row for row in rows if row["tries"]]
            if suspects:  # these failed together: fewer at a time, until it is clear whose fault it was
                limit = int(self.store.maintenance_get("landing_together:" + repo) or 1)
                rows = suspects[:max(1, limit)]
            self._guarded(rows[0], lambda _row, rows=rows: self._merge(rows[:TOGETHER]))

    def _guarded(self, row: dict[str, Any], step: Callable[[dict[str, Any]], None]) -> None:
        try:
            with self._busy:
                now = self.store.fetchone("SELECT state FROM landings WHERE job_id=?", (row["job_id"],)) or {}
                if now.get("state") == row["state"]:  # not taken back since the list was read
                    step(row)
        except Exception as exc:  # the network or GitHub: looked at again on the next pass
            log.warning("landing of %s: %s", row["job_id"], str(exc)[:300])

    def _merge(self, rows: list[dict[str, Any]]) -> None:
        """Put the waiting work on the newest base, all in one, and send it to the checks."""
        repo, base = rows[0]["repo"], rows[0]["base"]
        fit = []
        for row in rows:
            state = (self.store.fetchone("SELECT state FROM landings WHERE job_id=?", (row["job_id"],)) or {}).get("state")
            if state != "waiting":
                continue
            if against := self._changed(row, self._folder(row)):
                self._set(row, "reviewed again", against)
            else:
                fit.append(row)
        if not fit:
            return
        home, address, ref = self._folder(fit[0]), self.address(repo), "refs/landing/" + base
        git(home, "fetch", "-q", "--no-tags", address, f"+refs/heads/{base}:{ref}")
        base_sha = git(home, "rev-parse", ref)
        with tempfile.TemporaryDirectory(prefix="landing-") as room:
            place = str(Path(room) / "work")
            git(home, "worktree", "add", "-q", "--detach", place, base_sha)
            try:
                taken = [row for row in fit if self._add(row, place, base, base_sha)]
                if not taken:
                    return
                if len(taken) > 1:
                    # One merge around them all: its first parent is the base, so a check can see what is new.
                    top = git(place, "rev-parse", "HEAD")
                    git(place, "checkout", "-q", "--detach", base_sha)
                    names = "\n".join(f"- {self._title(row)}, {row['job_id']}" for row in taken)
                    git(place, "merge", "-q", "--no-ff", "-m", f"Merge: {len(taken)} pieces of approved work\n\n{names}", top)
                merged = git(place, "rev-parse", "HEAD")
            finally:
                git(home, "worktree", "remove", "--force", place)
        # A second try has the same files as the first. Pushed over it, GitHub finds nothing changed and, with
        # checks that ask for certain paths, starts none. So the branch goes first and comes as a new one.
        branch = self._branch({"base_sha": base_sha})
        if git(home, "ls-remote", address, f"refs/heads/{branch}"):
            git(home, "push", "-q", address, f":refs/heads/{branch}")
        git(home, "push", "-q", address, f"{merged}:refs/heads/{branch}")
        detail = "the checks are running" + (f" for {len(taken)} pieces of work together" if len(taken) > 1 else "")
        for row in taken:
            self._set(row, "checks", detail, repo=repo, base=base, base_sha=base_sha, merged_sha=merged,
                      pushed_at=self.now(), looked_at=self.now())

    def _add(self, row: dict[str, Any], place: str, base: str, base_sha: str) -> bool:
        """Merge one piece of work into the place where it all comes together. False: it does not go along."""
        sha = row["sha"]
        try:
            git(place, "cat-file", "-e", sha + "^{commit}")
        except GitError:  # a folder with a repository of its own
            git(place, "fetch", "-q", "--no-tags", self._folder(row), "HEAD")
        unrelated = False
        try:
            changed = git(place, "diff", "--name-only", f"{base_sha}...{sha}").splitlines()
        except GitError as exc:
            if "no merge base" not in str(exc).lower():
                raise
            unrelated = True
            job = self.store.fetchone("SELECT base_sha FROM jobs WHERE id=?", (row["job_id"],)) or {}
            job_base = str(job.get("base_sha") or "")
            folder = self._folder(row)
            if not job_base or not folder:
                self._genuine_stop(row, "it shares no history with the base: please look at it and merge it")
                return False
            try:
                changed = git(folder, "diff", "--name-only", f"{job_base}..{sha}").splitlines()
            except GitError:
                self._genuine_stop(row, "it shares no history with the base: please look at it and merge it")
                return False
        if not changed:
            self._done(row, base_sha, "it was already there")
            return False
        if any(name.startswith(_PROTECTED) for name in changed):
            self._genuine_stop(row, "it changes the checks themselves (.github/workflows): please look at it and merge it")
            return False
        if unrelated:
            patch = git(folder, "diff", "--binary", f"{job_base}..{sha}")
            patch_path = ""
            try:
                with tempfile.NamedTemporaryFile("w", suffix=".patch", delete=False, encoding="utf-8") as clean:
                    clean.write(patch.rstrip("\n") + "\n")
                    patch_path = clean.name
                git(place, "apply", "--binary", "--whitespace=nowarn", patch_path)
                git(place, "add", "-A")
                git(place, "commit", "-q", "-m", self._message(row))
                return True
            except GitError:
                points = [f"Merge the newest origin/{base} into this branch and resolve the conflicts in: "
                          + ", ".join(changed[:20]) + ". Keep what both sides do."]
                self._back(row, f"it clashes with the newest {base}", points)
                return False
            finally:
                if patch_path:
                    Path(patch_path).unlink(missing_ok=True)
        before = git(place, "rev-parse", "HEAD")
        if not self._clashes(place, row):
            return True
        if before == base_sha:
            clashing = git(place, "diff", "--name-only", "--diff-filter=U").splitlines()
        else:  # With other waiting work, or with the base itself? Only the second is a reason to send it back.
            git(place, "reset", "-q", "--hard", base_sha)
            clashing = self._clashes(place, row)
        git(place, "reset", "-q", "--hard", before)
        if clashing:
            points = [f"Merge the newest origin/{base} into this branch and resolve the conflicts in: "
                      + ", ".join(clashing[:20]) + ". Keep what both sides do."]
            self._back(row, f"it clashes with the newest {base}", points)
        return False  # otherwise it stays waiting and goes with the next ones

    def _clashes(self, place: str, row: dict[str, Any]) -> list[str]:
        try:
            git(place, "merge", "-q", "--no-ff", "-m", self._message(row), row["sha"])
        except GitError:
            clashing = git(place, "diff", "--name-only", "--diff-filter=U").splitlines()
            if not clashing:
                raise
            return clashing
        return []

    def _together(self, row: dict[str, Any]) -> list[dict[str, Any]]:
        """All the work in the same run of the checks, this one included."""
        return self.store.fetchall(
            "SELECT * FROM landings WHERE state='checks' AND repo=? AND merged_sha=? ORDER BY queued_at",
            (row["repo"], row["merged_sha"]))

    def _apart(self, gone: dict[str, Any], rows: list[dict[str, Any]]) -> None:
        """One does not go along any more, and the tried commit holds it: the others are merged again without it."""
        self._remove_branch(gone, self._folder(gone))
        for row in rows:
            if row["job_id"] != gone["job_id"]:
                self._set(row, "waiting", "merged and checked again: other work in the same run was taken out")

    def _look(self, row: dict[str, Any]) -> None:
        if self.now() - float(row["looked_at"] or 0) < LOOK_S:
            return
        rows = self._together(row)
        self.store.execute("UPDATE landings SET looked_at=? WHERE merged_sha=? AND state='checks'", (self.now(), row["merged_sha"]))
        if self._not_any_more(rows):  # its checks are of no use now, and others wait for this place
            return
        age, repo = self.now() - float(row["pushed_at"] or 0), row["repo"]
        runs = self._runs(repo, row["merged_sha"])
        red = [run for run in runs if run.get("conclusion") in _RED]
        merge_note, left_out = "", []
        if red:
            blamed, left_out, pending, unsure = self._blame(row, red)
            if blamed:
                current_sigs = _failure_signatures(blamed)
                if len(rows) > 1:
                    self.store.maintenance_set("landing_together:" + repo, str(len(rows) // 2))
                    self._remove_branch(row, self._folder(row))
                    for one in rows:
                        self._set(one, "waiting", f"the checks failed for {len(rows)} pieces of work together: tried in halves",
                                  {"failing": [name for _, tests in blamed for name in tests][:20],
                                   "failing_sigs": sorted(current_sigs)[:40]}, tries=1)
                    return
                tries = int(row["tries"] or 0)
                if not tries:
                    # Once more on the newest base: a test that fails now and then is not this work's fault.
                    self._remove_branch(row, self._folder(row))
                    return self._set(row, "waiting", "the checks failed once and run again",
                                     {"failing_sigs": sorted(current_sigs)[:40]}, tries=1)
                prior_sigs = self._seen_failure_signatures(row)
                if prior_sigs and not (current_sigs & prior_sigs) and tries < MAX_DISJOINT_RETRIES:
                    # A different test failed than on earlier try(s): neither has failed twice yet.
                    self._remove_branch(row, self._folder(row))
                    return self._set(row, "waiting", "a different check failed once and runs again",
                                     {"failing_sigs": sorted(current_sigs)[:40]}, tries=tries + 1)
                if pending and age < BASE_WAIT_S:
                    return  # The base branch's own run may still show the same failures.
                points = [self._why(repo, run, tests, unsure) for run, tests in blamed[:3]]
                return self._back(row, _FAILED_TWICE, points)
            # Every failure is on the base branch too: go on as if it had passed, and write down what was left out.
            merge_note = "already red on the base: " + ", ".join(str(run.get("name") or "") for run in red[:3])
        if not runs and age > NO_CHECKS_S:
            self._remove_branch(row, self._folder(row))
            if any(event.get("sha") == row["sha"] and event.get("detail") == _SENT_AGAIN for event in self._events(row["job_id"])):
                return self._each(rows, lambda one: self._stop(one, "no checks started for it, twice"))
            return self._each(rows, lambda one: self._set(one, "waiting", _SENT_AGAIN))
        if not runs or any(run.get("status") != "completed" for run in runs):
            if age > TOO_LONG_S:
                self._remove_branch(row, self._folder(row))
                return self._each(rows, lambda one: self._stop(one, "its checks do not finish"))
            return None
        if age < SETTLE_S:
            return None
        self._push(rows, merge_note, left_out)
        return None

    def _seen_failure_signatures(self, row: dict[str, Any]) -> set[str]:
        """Normalized failure signatures already seen during this landing cycle for ``row['sha']``."""
        seen: set[str] = set()
        for event in reversed(self._events(row["job_id"])):
            if event.get("state") == "sent back":
                break
            if event.get("sha") != row["sha"]:
                continue
            for sig in event.get("failing_sigs") or ():
                if sig:
                    seen.add(str(sig))
        return seen

    @staticmethod
    def _each(rows: list[dict[str, Any]], step: Callable[[dict[str, Any]], None]) -> None:
        for row in rows:
            step(row)

    def _blame(self, row: dict[str, Any], red: list[dict[str, Any]]) -> tuple[
            list[tuple[dict[str, Any], list[str]]], list[str], bool, bool]:
        """Which failures are this work's own: those that the base branch does not have.

        Tests are compared, not checks: the parts of a split suite hold other tests as soon as one is added.
        On which screen size a test fails is written down but not compared: a test that fails now and then on
        the base does so on another size each time. Nothing goes live before the base itself is clean.
        Returns the red checks with their own failures, the failures left out because the base has them,
        whether the base's checks still run, and whether the base could not be asked about all of them.
        """
        repo, families = row["repo"], {_family(run) for run in red}
        there: set[str] = set()
        nameless: set[str] = set()
        pending, open_families = False, set(families)
        log_of_base = git(self._folder(row), "rev-list", "--first-parent", f"--max-count={BASE_COMMITS}", row["base_sha"])
        for number, sha in enumerate(log_of_base.split()):
            asked, runs = set(open_families), self._runs_of_base(repo, sha)
            for family in asked:
                mine = [run for run in runs if _family(run) == family]
                for run in mine:
                    if run.get("conclusion") in _RED - {"cancelled"}:
                        tests = self._failing(repo, run)
                        there.update(_any_size(name) for name in tests or ())
                        if tests is None:
                            nameless.add(str(run.get("name") or ""))
                if number == 0 and any(run.get("status") != "completed" for run in mine):
                    pending = True
                elif mine and all(run.get("status") == "completed" and run.get("conclusion") != "cancelled" for run in mine):
                    open_families.discard(family)
            if not open_families:
                break
        blamed, left_out = [], []
        for run in red:
            tests = self._failing(repo, run)
            if tests is None:
                # No names on either side: the check itself is all there is to compare.
                if str(run.get("name") or "") in nameless:
                    left_out.append(f"{run.get('name')} (its tests were not named)")
                else:
                    blamed.append((run, []))
                continue
            left_out += [name for name in tests if _any_size(name) in there]
            if own := [name for name in tests if _any_size(name) not in there]:
                blamed.append((run, own))
        return blamed, sorted(set(left_out)), pending, bool(open_families)

    def _runs_of_base(self, repo: str, sha: str) -> list[dict[str, Any]]:
        """The checks of a commit on the base. Once they are all finished they are not asked for again."""
        if sha not in self._read:
            runs = self._runs(repo, sha)
            if not runs or any(run.get("status") != "completed" for run in runs):
                return runs
            self._read[sha] = runs
        return self._read[sha]

    def _notes(self, repo: str, run: dict[str, Any]) -> list[dict[str, Any]]:
        """What a finished check wrote down. It does not change any more, and reading is limited: asked once."""
        if run["id"] not in self._read:
            if len(self._read) > 500:
                self._read.clear()
            self._read[run["id"]] = list(self._ask(f"/repos/{repo}/check-runs/{run['id']}/annotations?per_page=100") or [])
        return self._read[run["id"]]

    def _failing(self, repo: str, run: dict[str, Any]) -> dict[str, str] | None:
        """Every failure of a red check by name, with its message. None: there may be more than the check named."""
        notes = self._notes(repo, run)
        failures = [note for note in notes if note.get("annotation_level") == "failure"
                    and not _EXIT_CODE.match(str(note.get("message") or "").strip())]
        for note in notes:
            if "Playwright Run Summary" in str(note.get("title") or ""):
                names = _playwright_failures(str(note.get("message") or ""))
                if names is None:
                    return None
                said = {_test_name(str(failure.get("title") or "")): _said(failure) for failure in reversed(failures)}
                return {name: said.get(name, "") for name in names}
        if not failures or len(failures) >= NOTES_FULL:
            return None
        return {f"{note.get('path')} {(str(note.get('message') or '').splitlines() or [''])[0]}": _said(note)
                for note in failures}

    def _push(self, rows: list[dict[str, Any]], note: str = "", left_out: list[str] | None = None) -> None:
        row = rows[0]
        folder, base = self._folder(row), row["base"]
        if self._not_any_more(rows) or self.on_hold(row["repo"]):
            return None
        address = self.address(row["repo"])
        current = git(folder, "ls-remote", address, f"refs/heads/{base}").split("\t")[0]
        if current != row["base_sha"]:
            self._remove_branch(row, folder)
            return self._each(rows, lambda one: self._set(one, "waiting", f"{base} moved on, merged and checked again"))
        # The base's own checks may still run. They are not waited for: this very commit has its results already.
        # Without force: if somebody was faster, this is refused and the next pass starts again.
        git(folder, "push", "-q", address, f"{row['merged_sha']}:refs/heads/{base}")
        self._remove_branch(row, folder)
        return self._each(rows, lambda one: self._done(one, row["merged_sha"], f"on {base}, {note}" if note else f"on {base}", left_out))

    # Helpers ------------------------------------------------------------------

    def _runs(self, repo: str, sha: str) -> list[dict[str, Any]]:
        return list(self._ask(f"/repos/{repo}/commits/{sha}/check-runs?per_page=100").get("check_runs") or [])

    def _ask(self, path: str) -> Any:
        """One call to GitHub, or an error when this hour's share is used up: the next pass goes on from there."""
        self._calls = [at for at in self._calls if self.now() - at < 3600.0]
        if len(self._calls) >= CALLS_AN_HOUR:
            raise RuntimeError("this hour's calls to GitHub are used up")
        self._calls.append(self.now())
        return self.fetch(path)

    def _why(self, repo: str, run: dict[str, Any], tests: list[str], unsure: bool = False) -> str:
        name = str(run.get("name") or "a check")
        msg = f'The check "{name}" fails on this work merged with the newest base.'
        if unsure:
            msg += (" The base branch has no finished run to compare with: try these on the base first. What fails"
                    " there too is not from this work; repair it all the same.")
        if tests:
            said = self._failing(repo, run) or {}
            msg += f" {len(tests)} failing here and not on the base: " + " | ".join(
                f"{test}: {said.get(test, '')}" for test in tests[:6])
            if len(tests) > 6:
                msg += " | also: " + ", ".join(tests[6:20])
            return msg + " Find out why with the project's own tests and repair the cause, not the test."

        # Read the check's log: failing test names and the last 60 lines.
        output = ""
        try:
            full = self._ask(f"/repos/{repo}/check-runs/{run['id']}") or {}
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
            for note in self._notes(repo, run):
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

    def _not_any_more(self, rows: list[dict[str, Any]]) -> bool:
        """Is some of this work not approved any more? Then what was tried is of no use, and the rest starts again."""
        gone = [(row, against) for row in rows if (against := self._changed(row, self._folder(row)))]
        if gone:
            self._apart(gone[0][0], [row for row in rows if row["job_id"] not in {one["job_id"] for one, _ in gone}])
            for row, against in gone:
                self._set(row, "reviewed again", against)
        return bool(gone)

    def _message(self, row: dict[str, Any]) -> str:
        return f"Merge: {self._title(row)}\n\nReviewed, checked and merged by Curator, {row['job_id']}."

    def _title(self, row: dict[str, Any]) -> str:
        job = self.store.fetchone("SELECT title FROM jobs WHERE id=?", (row["job_id"],)) or {}
        return re.sub(r"\s+", " ", str(job.get("title") or "approved work")).strip()[:100]

    def _branch(self, row: dict[str, Any]) -> str:
        """One run of the checks at a time for each repository, so the base commit is name enough."""
        return f"land/{str(row['base_sha'])[:12]}"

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

    def _done(self, row: dict[str, Any], sha: str, detail: str, left_out: list[str] | None = None) -> None:
        self._set(row, "merged", detail, {"already_red_on_base": left_out} if left_out else None, merged_sha=sha)

    def _back(self, row: dict[str, Any], why: str, points: list[str]) -> None:
        if row.get("merged_sha"):
            self._remove_branch(row, self._folder(row))
        latest = self.store.fetchone("SELECT MAX(round) AS n FROM reviews WHERE job_id=?", (row["job_id"],)) or {}
        self._set(row, "sent back", why, {"points": points, "round": latest.get("n") or 0})
        self.send_back(dict(self.store.fetchone("SELECT * FROM jobs WHERE id=?", (row["job_id"],)) or {}), why, points)

    def _stop(self, row: dict[str, Any], why: str) -> None:
        """An ordinary mechanical landing stop: the job fails recoverably and self-recovery retries it."""
        self._set(row, "failed", why)
        # Move the job itself to recoverable failed and emit FAILED so self_recovery
        # can pick it up again; a landing row alone leaves the job stuck as done.
        self.needs_person(row["job_id"], f"Approved, but it cannot land by itself: {why}", False)

    def _genuine_stop(self, row: dict[str, Any], why: str) -> None:
        """A safety or merge approval only a person can give: the job waits for them, not for a retry."""
        self._set(row, "needs a person", why)
        self.needs_person(row["job_id"], f"Approved, but it cannot land by itself: {why}", True)


def _family(run: dict[str, Any]) -> str:
    """The check without its part: "hermetic" for "hermetic (hermetic-desktop, 4)"."""
    return str(run.get("name") or "").split(" (")[0]


def _test_name(line: str) -> str:
    """Playwright's line for a test, without the place in the file: that moves with every edit above it."""
    return re.sub(r"(?<=\.[jt]s):\d+:\d+(?= )", "", line.strip()).rstrip(" ─")


def _any_size(name: str) -> str:
    """The test without the screen size it ran on: "[hermetic-mobile] > file > title"."""
    return re.sub(r"^\[[^\]]*\] \u203a ", "", name)


def _failure_signatures(blamed: list[tuple[dict[str, Any], list[str]]]) -> set[str]:
    """Normalized failure identities for one landing check run.

    Named tests strip their viewport prefix so the same test failing on desktop
    and then mobile counts as failing twice, while two unrelated tests flaking
    once each do not. A check without named tests falls back to its check name.
    """
    sigs: set[str] = set()
    for run, tests in blamed:
        if tests:
            for name in tests:
                sigs.add(_any_size(name))
        else:
            sigs.add(f"check:{run.get('name') or ''}")
    return sigs


def _playwright_failures(summary: str) -> list[str] | None:
    """The failed tests of a run's summary; None when it does not name them all."""
    if "not a part of any test" in summary or re.search(r"^\s*\d+ interrupted\s*$", summary, re.M):
        return None
    names: list[str] = []
    expected, inside = 0, False
    for line in summary.splitlines():
        if head := re.match(r"\s*(\d+) (failed|flaky|skipped|did not run|passed)\b", line):
            inside = head[2] == "failed"
            expected = int(head[1]) if inside else expected
        elif inside and line.strip().startswith("["):
            names.append(_test_name(line))
    return names if names and len(names) == expected else None


def _said(note: dict[str, Any]) -> str:
    return f"{note.get('path')}:{note.get('start_line')} {str(note.get('message'))[:600]}"


def _repository(folder: str) -> str:
    """owner/name of the folder's origin, or '' if git cannot read it."""
    try:
        remote = git(folder, "remote", "get-url", "origin")
    except (GitError, OSError):
        return ""
    found = re.search(r"[:/]([^/:]+/[^/]+?)(?:\.git)?/?$", remote)
    return found.group(1) if found else ""

