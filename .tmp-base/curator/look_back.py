"""When nothing else is to do, Curator reads its merged work once more and repairs what the review missed.

One reviewer reads a merged change beside the files as they are today and names the worst fault it sees.
A second, different one is then asked whether exactly that is true. Only when both say so does an ordinary job
repair it, with its own review and merge. Neither has written or reviewed the change before.

It never holds up a job: it begins only when no job waits or runs, it takes no coder's place, and a job that comes
in the meantime starts at once. Only free online models are asked, and a few times a day
(``CURATOR_LOOK_BACKS_A_DAY``, 0 is off), because they share their free requests with the jobs.
"""
from __future__ import annotations

import json
import logging
import os
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .landing import git, push_address, repositories
from .probes import harness_executor
from .reviewer import bounded_diff, parse_review_verdict, rank_reviewer_routes, reviewer_timeout
from .store import Store, epoch_to_iso, utc_now_iso

log = logging.getLogger("curator.look_back")

#: After a pass in which no reviewer answered.
NOBODY_S = 1800.0
#: A repair in one of these states is still open; a second one waits until it is through.
_OVER = ("done", "cancelled", "failed", "rejected")
REQUESTED_BY = "look back"

_FORM = '{"verdict": "approved" | "needs_fixes", "summary": "<1-2 sentences>", "issues": [{"severity": "high"|"medium", "file": "<path>", "detail": "<what happens to whom, why, and the repair>"}]}'

#: Two models can believe the same wrong thing about a TV or a service; the files cannot correct that.
_PROOF = (
    "How a device, a browser, a library or an outside service behaves is not in these files, and what you remember of it"
    " may be wrong. A fault that rests on it counts only with proof: the words of the library's own source or"
    " documentation in this folder, or a command you ran and what it printed. Quote it in the detail. Without proof it is not a fault.\n"
)


def _first_question(job: dict[str, Any], brief: str, diff: str, lessons: str) -> str:
    return (
        "This change was approved and merged some time ago. Look for what its review missed.\n"
        "The folder you are in holds the whole project as it is today. Read the files there: a fault that was repaired"
        " since then does not count.\n"
        "Name only the ONE worst real fault: something a person using the program would run into, lost data, or a hole in the"
        " security. Not style, not a missing test, not something you could not see in the files. If there is none,"
        " say \"approved\" with no issues; that is a good answer.\n"
        f"{_PROOF}"
        f"Change nothing. Reply with STRICT JSON only:\n{_FORM}\n{lessons}\n\n"
        f"## What was asked for\n{job.get('title') or ''}\n{brief[:8000]}\n\n## The merged change\n{diff}\n"
    )


def _second_question(fault: dict[str, Any]) -> str:
    return (
        "Somebody says that this project has the fault below. It may well be wrong. Read the files in this folder, follow"
        " the code from where it is called, and decide by what you see there.\n"
        "Say \"needs_fixes\" only when the fault really happens today, with the steps that lead to it in the detail."
        " Say \"approved\" when it does not happen, cannot be reached or was repaired already.\n"
        f"{_PROOF}"
        f"Change nothing. Reply with STRICT JSON only:\n{_FORM}\n\n## The fault\nFile: {fault['file']}\n{fault['detail']}\n"
    )


def _brief(row: dict[str, Any], title: str, fault: dict[str, Any], confirmed: str) -> str:
    return (
        f"# {title}\n\nThe merged work \"{row['title'] or row['job_id']}\" ({str(row['merged_sha'])[:9]}) has a fault that its review missed."
        " Two reviewers found it on their own.\n\n"
        f"File: {fault['file']}\n\n{fault['detail']}\n\nThe second reviewer: {confirmed}\n\n"
        "1. Write a test that fails because of this fault, and see it fail.\n"
        "2. Repair the cause, nothing else. Never remove or hide what does not work.\n"
        "3. Run that test and the tests of the files you touched, then commit.\n\n"
        "If the fault does not exist, change nothing and say in your report how you found out.\n"
    )


class LookBack:
    def __init__(self, curator: Any, idle: Callable[[], bool], submit: Callable[[dict[str, Any]], dict[str, Any]], *,
                 address: Callable[[str], str] = push_address, now: Callable[[], float] = time.time) -> None:
        self.curator, self.idle, self.submit, self.address, self.now = curator, idle, submit, address, now
        self.store: Store = curator.store
        self.rest_until = 0.0

    def tick(self) -> None:
        if self.now() < self.rest_until or not self.idle() or self._enough_for_today() or self._repair_open():
            return
        row = self._next()
        if row is None:
            return
        job = self.store.fetchone("SELECT * FROM jobs WHERE id=?", (row["job_id"],)) or {}
        folder = self._folder(row)
        if str(job.get("privacy") or "private") == "private" or not folder or not row["base_sha"]:
            return self._note(row, "not looked at", detail="private work" if folder and row["base_sha"] else "its code is not here any more")
        with tempfile.TemporaryDirectory(prefix="curator-look-back-") as place:
            today = f"refs/landing/{row['base']}"
            git(folder, "fetch", "-q", "--no-tags", self.address(row["repo"]), f"+refs/heads/{row['base']}:{today}")
            here = str(Path(place) / "project")
            git(folder, "worktree", "add", "-q", "--detach", here, today)
            try:
                self._ask(row, job, folder, here, today)
            finally:
                git(folder, "worktree", "remove", "--force", here)

    # What to look at ------------------------------------------------------

    def _enough_for_today(self) -> bool:
        most = int(os.environ.get("CURATOR_LOOK_BACKS_A_DAY", "8") or 0)
        day = epoch_to_iso(self.now() - 86400.0)
        asked = self.store.fetchone("SELECT COALESCE(SUM(asked), 0) AS n FROM look_backs WHERE updated_at>?", (day,)) or {"n": 0}
        return int(asked["n"]) >= most

    def _repair_open(self) -> bool:
        marks = ",".join("?" * len(_OVER))
        return self.store.fetchone(
            f"SELECT 1 FROM look_backs b JOIN jobs j ON j.id=b.repair_job_id WHERE j.state NOT IN ({marks}) LIMIT 1", _OVER) is not None

    def _next(self) -> dict[str, Any] | None:
        """A fault that waits for its second opinion, else the newest merged work nobody looked back on."""
        repos = repositories()
        rows = self.store.fetchall(
            "SELECT l.job_id, l.sha, l.repo, l.base, l.base_sha, l.merged_sha, j.title, b.state AS seen, b.reviewer, b.fault_json FROM landings l"
            " JOIN jobs j ON j.id=l.job_id LEFT JOIN look_backs b ON b.job_id=l.job_id"
            " WHERE l.state='merged' AND (b.job_id IS NULL OR b.state='named') ORDER BY b.state IS NULL, l.updated_at DESC")
        return next((row for row in rows if row["repo"] in repos), None)

    def _folder(self, row: dict[str, Any]) -> str:
        return str(self.curator._find_repo_dir_containing(str(row["merged_sha"])) or "")

    # Asking ---------------------------------------------------------------

    def _ask(self, row: dict[str, Any], job: dict[str, Any], folder: str, here: str, today: str) -> None:
        if row["seen"] == "named":
            fault = json.loads(row["fault_json"])
            prompt = _second_question(fault)
        else:
            fault, base, merged = {}, str(row["base_sha"]), str(row["merged_sha"])
            brief = Path(str(job.get("brief_path") or ""))
            asked = brief.read_text(encoding="utf-8", errors="replace") if brief.is_file() else ""
            # Its own changes: other work may have been merged together with it.
            prompt = _first_question(job, asked, bounded_diff(git(here, "diff", f"{base}...{row['sha'] or merged}"), base, merged),
                                     self.curator.lessons.prompt_for_job(job, asked) or "")
        answer = self._answer(job, prompt, here, str(row["reviewer"] or ""))
        if answer is None:
            self.rest_until = self.now() + NOBODY_S
            return
        model, verdict = answer
        issues = [one for one in verdict["issues"] if one["detail"] and one["severity"] != "low"]
        if verdict["verdict"] == "approved" or not issues:
            return self._note(row, "not confirmed" if fault else "nothing found", model, fault, detail=verdict["summary"])
        if not fault:
            return self._note(row, "named", model, issues[0], detail=verdict["summary"])
        self._note(row, "confirmed", model, fault, detail=issues[0]["detail"], repair=self._repair(row, job, folder, today, fault, issues[0]["detail"]))

    def _answer(self, job: dict[str, Any], prompt: str, here: str, first: str) -> tuple[str, dict[str, Any]] | None:
        known = {str(one["reviewer_route_id"] or "") for one in self.store.fetchall(
            "SELECT DISTINCT reviewer_route_id FROM reviews WHERE job_id=?", (job["id"],))}
        known |= {str(one["native_id"]) for one in self.store.fetchall("SELECT id, native_id FROM routes") if one["id"] in known} | {first}
        for route in rank_reviewer_routes(self.curator, job):
            model = str(route.get("native_id") or "")
            if model in known or str(route.get("id")) in known or str(route.get("privacy_class") or "") == "local":
                continue
            try:
                said = self.curator._reviewer_said(
                    harness_executor(self.curator.harness, here)(model, prompt, reviewer_timeout(self.store, model), here))
            except Exception as exc:  # it refused or did not finish: the next one is asked
                log.info("look back: %s did not answer: %s", model, str(exc)[:200])
                self.curator._rest_the_route(route, str(getattr(exc, "state", "")), str(exc)[:300])
                continue
            verdict = parse_review_verdict(said)
            if verdict["verdict"] != "unparseable":
                return model, verdict
        return None

    # What comes of it -----------------------------------------------------

    def _repair(self, row: dict[str, Any], job: dict[str, Any], folder: str, today: str, fault: dict[str, Any], confirmed: str) -> str:
        name = f"look-back-{str(row['job_id'])[-8:]}"
        place = Path(str(job["worktree"])).parent / f"{row['repo'].split('/')[-1]}-{name}"
        git(folder, "worktree", "prune")
        git(folder, "worktree", "add", "-q", "-B", f"curator/{name}", str(place), today)
        title = f"Repair what a review missed in {fault['file'] or row['title'] or row['job_id']}"[:160]
        made = self.submit({
            "worktree": str(place), "kind": job["kind"], "privacy": job["privacy"], "lane": job["lane"], "priority": job["priority"],
            "requested_by": REQUESTED_BY, "title": title, "brief": _brief(row, title, fault, confirmed)})
        return str(made.get("id") or made.get("job_id") or (made.get("job") or {}).get("id") or "")

    def _note(self, row: dict[str, Any], state: str, model: str = "", fault: dict[str, Any] | None = None, *,
              detail: str = "", repair: str = "") -> None:
        self.store.execute(
            "INSERT INTO look_backs (job_id, state, reviewer, fault_json, detail, repair_job_id, asked, updated_at) VALUES (?,?,?,?,?,?,?,?)"
            " ON CONFLICT(job_id) DO UPDATE SET state=excluded.state, detail=excluded.detail, repair_job_id=excluded.repair_job_id,"
            " asked=look_backs.asked+excluded.asked, updated_at=excluded.updated_at",
            (row["job_id"], state, model, json.dumps(fault) if fault else "", detail[:2000], repair, 1 if model else 0, utc_now_iso()))
        self.store.append_event(str(row["job_id"]), "LOOKED_BACK", {
            "state": state, "reviewer_model": model, "fault": fault or None, "detail": detail[:600], "repair_job_id": repair})
        log.info("look back on %s: %s", row["job_id"], state)
