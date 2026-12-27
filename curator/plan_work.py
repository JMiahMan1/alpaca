"""The next work comes from the plan: while there is room, one open item of the plan file becomes one job.

The plan is a markdown file in the repository, named by the operator (``CURATOR_PLAN=owner/name:path``): a heading
``## P0 ...`` for each priority and a heading ``### ...`` for each item. The newest version on the base branch counts.

The job itself looks at the real state first, because it can read the whole code: it takes out of the plan what is
done and builds at most three points of the rest. When that is merged and something is left of the item, the item
gets its next job. An item with a line ``Waits for: ...`` waits for a person and is left alone. An item that two jobs
in a row did not make shorter is put aside, and a person is told: so no item gets jobs without end.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from collections.abc import Callable
from typing import Any

from .going_live import folder_of
from .landing import git, push_address, repositories
from .store import Store, utc_now_iso

log = logging.getLogger("curator.plan_work")

LOOK_S = 300.0
#: Jobs that did not change their item, before the item is put aside.
TRIES = 2
#: Unfinished jobs of any kind; above it nothing is taken from the plan.
ROOM = 5
_OVER = ("done", "cancelled", "failed", "rejected")

Submit = Callable[[str, str, str, str, str, str], str]


def plan_file() -> tuple[str, str]:
    repo, _, path = os.environ.get("CURATOR_PLAN", "").strip().partition(":")
    return repo, path


def items(text: str) -> list[dict[str, Any]]:
    """The items of the plan in the order they are to be done."""
    found: list[dict[str, Any]] = []
    level, item = None, None
    for line in text.splitlines():
        if line.startswith("## "):
            head = re.match(r"## P(\d)\b", line)
            level, item = int(head.group(1)) if head else None, None
        elif line.startswith("### ") and level is not None:
            item = dict(level=level, title=line[4:].strip(), lines=[])
            found.append(item)
        elif item is not None:
            item["lines"].append(line)
    for item in found:
        body = "\n".join(item.pop("lines")).strip()
        # Its name without the owners and the state behind it: those change while the item is worked on.
        item.update(body=body, key=re.split(r" \(| - ", item["title"])[0].strip(),
                    waits=bool(re.search(r"^\W*Waits for:", body, re.MULTILINE)),
                    mark=hashlib.sha256((item["title"] + body).encode()).hexdigest()[:16])
    return sorted(found, key=lambda one: one["level"])


def brief_for(item: dict[str, Any], path: str, underway: list[str]) -> str:
    others = "".join(f"- {title}\n" for title in underway)
    return (
        f"# {item['key']}\n\n"
        f"This is the item \"{item['title']}\" of {path} (P{item['level']}). Its text is at the end.\n\n"
        "1. Look at the real state first. The plan is often behind: check every point of the item in the code and its tests."
        f" In {path}, take out of this item what is done, and note it under \"Recently closed\" with the file that proves it."
        " Change no other item.\n"
        "2. Build what is most important of the rest: at most three small points that belong together, complete, with their tests."
        " Leave out what another job is building (listed below)."
        " Keep every existing feature and access check. Text on a page must fit narrow phones and enlarged letters.\n"
        f"3. Leave in {path} exactly what is still open. If all of that needs a person or a device that is not here, add a line"
        " \"Waits for: \" with what is needed; the same if the rest belongs to another repository. If nothing is left, take the item out.\n\n"
        "Done means: the tests of what you changed pass, the plan says what is true, and it is committed on this branch."
        " No names, addresses, server details or secrets in code, documents or commit messages.\n\n"
        + (f"## Being built by other jobs now\n\n{others}\n" if others else "")
        + f"## The item\n\n{item['body']}\n")


class PlanWork:
    def __init__(self, store: Store, submit: Submit, tell: Callable[[str, str], None], *,
                 read: Callable[[str, str, str], tuple[str, str]] | None = None, now: Callable[[], float] = time.time) -> None:
        self.store, self.submit, self.tell, self.now = store, submit, tell, now
        self.read = read or self._newest_plan
        self.next = 0.0

    def tick(self) -> str | None:
        """Start at most one job; its id, or nothing."""
        repo, path = plan_file()
        base = repositories().get(repo)
        if not path or not base or self.now() < self.next or self._unfinished() >= self._room():
            return None
        self.next = self.now() + LOOK_S
        text, head = self.read(repo, base, path)
        known = self._known()
        for item in items(text):
            before = known.get(item["key"]) or dict()
            if item["waits"] or before.get("aside") == item["mark"] or not self._over(str(before.get("job") or "")):
                continue
            size, least = len(item["body"]), int(before.get("least") or 0)
            fresh = not before or "aside" in before or size < least
            tries = 1 if fresh else int(before.get("tries") or 0) + 1
            if tries > TRIES:
                known[item["key"]] = dict(before, aside=item["mark"])
                self._remember(known)
                self.tell(str(before["job"]), f"The plan item \"{item['key']}\" did not move in {TRIES} jobs; it is put aside until its text changes.")
                continue
            name = "plan-" + re.sub(r"[^a-z0-9]+", "-", item["key"].lower())[:40].strip("-") + "-" + head[:7]
            job = self.submit(repo, base, head, name + (f"-{int(self.now()) % 100000}" if before else ""), item["key"], brief_for(item, path, self._underway()))
            known[item["key"]] = dict(job=job, mark=item["mark"], tries=tries, least=size if fresh else least)
            self._remember(known)
            log.info("from the plan: %s is %s", item["key"], job)
            self.next = self.now()  # there may be room for another one
            return job
        return None

    def state(self) -> list[dict[str, Any]]:
        """What became of each item that was taken from the plan."""
        return [dict(one, item=key) for key, one in self._known().items()]

    def _unfinished(self) -> int:
        marks = ",".join("?" for _ in _OVER)
        return int(self.store.fetchone(f"SELECT COUNT(*) AS n FROM jobs WHERE state NOT IN ({marks})", _OVER)["n"])

    def _underway(self) -> list[str]:
        """Titles of the work that is not on the base branch yet."""
        rows = self.store.fetchall(
            "SELECT j.title FROM jobs j LEFT JOIN landings l ON l.job_id=j.id WHERE COALESCE(j.title,'')<>'' AND"
            " (j.state NOT IN ('done','cancelled','failed','rejected') OR (j.state='done' AND l.state IN ('waiting','checks')))")
        return [str(row["title"]) for row in rows][:40]

    @staticmethod
    def _room() -> int:
        return int(os.environ.get("CURATOR_MAX_ACTIVE_JOBS") or 0) or ROOM

    def _over(self, job_id: str) -> bool:
        """Ended without a result, or merged. Approved work that still waits for its merge is not over."""
        job = self.store.fetchone("SELECT state FROM jobs WHERE id=?", (job_id,))
        if not job or job["state"] in ("cancelled", "failed", "rejected"):
            return True
        landed = self.store.fetchone("SELECT state FROM landings WHERE job_id=?", (job_id,))
        return bool(landed and landed["state"] == "merged")

    def _newest_plan(self, repo: str, base: str, path: str) -> tuple[str, str]:
        folder = folder_of(self.store, repo)
        git(folder, "fetch", "-q", "--no-tags", push_address(repo), base)
        head = git(folder, "rev-parse", "FETCH_HEAD").strip()
        return git(folder, "show", f"{head}:{path}"), head

    def _known(self) -> dict[str, Any]:
        return dict(json.loads(self.store.maintenance_get("plan_work") or "[]"))

    def _remember(self, known: dict[str, Any]) -> None:
        self.store.maintenance_set("plan_work", json.dumps(known), utc_now_iso())
