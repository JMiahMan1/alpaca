"""Open items of the plan become jobs by themselves: in order, one job per item, and never for ever."""
from __future__ import annotations

import pytest

from curator.plan_work import LOOK_S, PlanWork, brief_for, items
from curator.store import Store, utc_now_iso

REPO, BASE = "someone/things", "main"
PLAN = """# Plan
### Not an item
## P1: later
### Songs (ui)
- louder
## P0: first
### Doors (ui + gateway) - in progress
- close them
### Keys (ui)
Waits for: a person who has the key.
## Recently closed
### Windows
- done
"""


@pytest.fixture
def place(tmp_path, monkeypatch):
    monkeypatch.setenv("CURATOR_LANDING", f"{REPO}:{BASE}")
    monkeypatch.setenv("CURATOR_PLAN", f"{REPO}:docs/PLAN.md")
    monkeypatch.setenv("CURATOR_MAX_ACTIVE_JOBS", "2")
    store = Store(tmp_path / "curator.db")

    class Place:
        text, clock = PLAN, 1000.0
        made, told = [], []

        def submit(self, repo, base, head, name, title, brief):
            job = f"job_{len(self.made)}"
            self.made.append((title, name, brief))
            self.job(job, "queued")
            return job

        def job(self, job, state, landed=None):
            now = utc_now_iso()
            columns = [row["name"] for row in store.fetchall("PRAGMA table_info(jobs)") if (row["notnull"] and row["dflt_value"] is None) or row["pk"]]
            values = dict.fromkeys(columns, now) | dict(id=job, state=state, worktree="/w")
            names = ",".join(values)
            store.execute(f"INSERT OR REPLACE INTO jobs ({names}) VALUES ({','.join('?' * len(values))})", tuple(values.values()))
            if landed:
                store.execute("INSERT OR REPLACE INTO landings (job_id, repo, base, sha, state, queued_at, updated_at)"
                              " VALUES (?,?,?,?,?,?,?)", (job, REPO, BASE, "s", landed, now, now))

        def tick(self):
            self.clock += LOOK_S
            return self.work.tick()

    place = Place()
    place.made, place.told = [], []
    place.work = PlanWork(store, place.submit, lambda job, why: place.told.append((job, why)),
                          read=lambda *_: (place.text, "c" * 40), now=lambda: place.clock)
    return place


def test_the_items_in_the_order_they_are_to_be_done():
    assert [(one["key"], one["level"], one["waits"]) for one in items(PLAN)] == [
        ("Doors", 0, False), ("Keys", 0, True), ("Songs", 1, False)]


def test_one_job_for_each_item_while_there_is_room(place):
    assert place.tick() and place.tick()
    assert [one[0] for one in place.made] == ["Doors", "Songs"]
    assert place.tick() is None, "two unfinished jobs are the limit here"
    place.job("job_0", "done", "merged")
    place.text = PLAN.replace("### Doors (ui + gateway) - in progress\n- close them\n", "")
    assert place.tick() is None, "the item is gone and the other one is being built"


def test_what_is_left_of_an_item_gets_its_next_job(place):
    place.tick()
    place.job("job_0", "done", "checks")
    assert place.tick() == "job_1" and place.made[1][0] == "Songs", "not merged yet: not the same item again"
    place.job("job_0", "done", "merged")
    place.text = PLAN.replace("- close them", "- lock it")
    place.tick()
    assert place.made[2][0] == "Doors" and "- lock it" in place.made[2][2]


def test_an_item_that_does_not_move_is_put_aside_until_its_text_changes(place):
    place.text = PLAN.replace("### Songs (ui)\n- louder\n", "")
    for job in ("job_0", "job_1"):
        assert place.tick() == job
        place.job(job, "failed")
    assert place.made[0][1] != place.made[1][1], "each try has its own folder"
    assert place.tick() is None and len(place.told) == 1
    assert place.tick() is None and len(place.told) == 1
    place.text = place.text.replace("- close them", "- close them softly")
    assert place.tick() == "job_2"


def test_an_item_that_is_only_worded_differently_each_time_does_not_get_jobs_without_end(place):
    place.text = PLAN.replace("### Songs (ui)\n- louder\n", "")
    for number in range(20):
        if not (job := place.tick()):
            continue
        place.job(job, "done", "merged")
        place.text = place.text.replace("- close them", "- close them well") if number % 2 else place.text.replace("- close them well", "- close them")
    assert len(place.made) <= 4 and len(place.told) == 1


def test_off_without_a_plan(place, monkeypatch):
    monkeypatch.delenv("CURATOR_PLAN")
    assert place.tick() is None and not place.made


def test_the_brief_asks_for_the_real_state_first():
    text = brief_for(items(PLAN)[0], "docs/PLAN.md", ["Windows that open"])
    assert "Being built by other jobs now\n\n- Windows that open" in text
    assert text.startswith("# Doors") and "real state first" in text and "at most three" in text and "- close them" in text
