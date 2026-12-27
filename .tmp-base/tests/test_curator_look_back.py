"""Merged work is read once more: two different reviewers must agree before a job repairs anything."""
import json
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from curator import look_back
from curator.look_back import NOBODY_S, LookBack
from tests.test_curator_landing import REPO, commit, git
from tests.test_curator_reviewer import add_job, make_store

FAULT = {"severity": "high", "file": "b.txt", "detail": "the last word is lost"}


def says(verdict, *issues):
    return json.dumps({"verdict": verdict, "summary": "read", "issues": list(issues)})


class World:
    def __init__(self, tmp_path, monkeypatch):
        self.remote, self.work = tmp_path / "remote.git", tmp_path / "jobs" / "work"
        subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(self.remote)], check=True)
        subprocess.run(["git", "clone", "-q", str(self.remote), str(self.work)], check=True, capture_output=True)
        git(self.work, "config", "user.name", "T")
        git(self.work, "config", "user.email", "t@example.org")
        git(self.work, "checkout", "-qb", "main")
        base = commit(self.work, "a.txt", "one\n", "start")
        merged = commit(self.work, "b.txt", "a lost word\n", "the work")
        commit(self.work, "later.txt", "today\n", "newer")
        git(self.work, "push", "-q", "origin", "main")
        self.store = make_store(tmp_path)
        self.job = add_job(self.store, state="done", worktree=str(self.work), privacy="dev")
        self.store.execute("UPDATE jobs SET title='Write b', kind='backend_agentic', lane=2, priority=5")
        self.store.execute(
            "INSERT INTO landings (job_id, sha, state, repo, base, base_sha, merged_sha, queued_at, updated_at)"
            " VALUES (?,?,'merged',?,'main',?,?,'2026','2026')", (self.job, merged, REPO, base, merged))
        self.answers, self.asked, self.submitted, self.rested = {}, [], [], []
        self.free, self.time = True, 1.0e9
        self.routes = [{"id": name, "native_id": name, "privacy_class": "public"} for name in ("one", "two", "three")]
        monkeypatch.setenv("CURATOR_LANDING", f"{REPO}:main")
        monkeypatch.setattr(look_back, "rank_reviewer_routes", lambda _curator, _job: self.routes)
        curator = SimpleNamespace(
            store=self.store, harness=self, lessons=SimpleNamespace(prompt_for_job=lambda _job, _brief: "LESSONS"),
            _find_repo_dir_containing=lambda _sha: str(self.work), _reviewer_said=lambda text: text,
            _rest_the_route=lambda route, state, detail: self.rested.append(route["id"]))
        self.looker = LookBack(curator, lambda: self.free, self.submit, address=lambda _repo: str(self.remote), now=lambda: self.time)

    def probe(self, model, prompt, *, cwd, timeout):
        self.asked.append((model, prompt, sorted(one.name for one in Path(cwd).iterdir() if one.name != ".git")))
        answer = self.answers.get(model, "")
        if isinstance(answer, Exception):
            raise answer
        return answer

    def submit(self, body):
        self.submitted.append(body)
        self.store.execute("INSERT INTO jobs (id, state, worktree, created_at, updated_at) VALUES ('job_2','queued',?,'2026','2026')", (body["worktree"],))
        return {"job_id": "job_2"}

    @property
    def row(self):
        return self.store.fetchone("SELECT * FROM look_backs")


@pytest.fixture
def world(tmp_path, monkeypatch):
    return World(tmp_path, monkeypatch)


def test_two_reviewers_agree_and_a_job_repairs_it(world):
    world.answers = {"one": says("needs_fixes", FAULT), "two": says("needs_fixes", {**FAULT, "detail": "In other words: it drops the end."})}
    world.looker.tick()
    assert world.row["state"] == "named" and not world.submitted, "one reviewer alone makes no job"
    model, prompt, files = world.asked[0]
    assert model == "one" and "lost word" in prompt and "LESSONS" in prompt
    assert files == ["a.txt", "b.txt", "later.txt"], "it reads the project as it is today"
    world.looker.tick()
    assert [one[0] for one in world.asked] == ["one", "two"] and "the last word is lost" in world.asked[1][1]
    assert all("counts only with proof" in one[1] for one in world.asked), "what a device does is not taken from memory"
    assert world.row["state"] == "confirmed" and world.row["repair_job_id"] == "job_2"
    [order] = world.submitted
    assert "the last word is lost" in order["brief"] and "it drops the end" in order["brief"] and "see it fail" in order["brief"]
    assert order["privacy"] == "dev" and order["worktree"] != str(world.work)
    assert git(order["worktree"], "log", "-1", "--format=%s") == "newer", "a fresh folder from today's base"
    assert len(git(world.work, "worktree", "list").splitlines()) == 2, "the folders for reading are gone"


def test_a_fault_the_second_does_not_see_makes_no_job(world):
    world.answers = {"one": says("needs_fixes", FAULT), "two": says("approved")}
    world.looker.tick()
    world.looker.tick()
    world.looker.tick()
    assert world.row["state"] == "not confirmed" and not world.submitted and len(world.asked) == 2


@pytest.mark.parametrize("answer", [says("approved"), says("needs_fixes"), says("needs_fixes", {**FAULT, "severity": "low"})])
def test_good_work_is_read_once(world, answer):
    world.answers = {"one": answer}
    world.looker.tick()
    world.looker.tick()
    assert world.row["state"] == "nothing found" and len(world.asked) == 1


def test_nothing_happens_while_a_job_waits(world):
    world.free = False
    world.looker.tick()
    assert not world.asked and world.row is None


def test_neither_its_first_reviewer_nor_a_local_model_is_asked(world):
    world.store.execute("INSERT INTO reviews (job_id, round, decision, reviewer_route_id, created_at) VALUES (?,1,'approved','one','2026')", (world.job,))
    world.routes[1]["privacy_class"] = "local"
    world.answers = {"three": says("approved")}
    world.looker.tick()
    assert [one[0] for one in world.asked] == ["three"]


def test_when_nobody_answers_it_is_tried_again_later(world):
    world.answers = {"one": RuntimeError("no"), "two": "I think it is fine", "three": RuntimeError("no")}
    world.looker.tick()
    world.looker.tick()
    assert len(world.asked) == 3 and world.row is None and world.rested == ["one", "three"]
    world.time += NOBODY_S + 1
    world.answers["one"] = says("approved")
    world.looker.tick()
    assert world.row["state"] == "nothing found"


def test_private_work_goes_nowhere(world):
    world.store.execute("UPDATE jobs SET privacy='private'")
    world.looker.tick()
    assert not world.asked and world.row["state"] == "not looked at"


def test_one_repair_at_a_time_and_only_so_many_a_day(world, monkeypatch):
    world.answers = {"one": says("needs_fixes", FAULT), "two": says("needs_fixes", FAULT)}
    world.looker.tick()
    world.looker.tick()
    world.store.execute("INSERT INTO jobs (id, state, worktree, privacy, created_at, updated_at) VALUES ('job_3','done','/x','dev','2026','2026')")
    world.store.execute(
        "INSERT INTO landings (job_id, sha, state, repo, base, base_sha, merged_sha, queued_at, updated_at)"
        " SELECT 'job_3', sha, state, repo, base, base_sha, merged_sha, queued_at, updated_at FROM landings")
    world.looker.tick()
    assert len(world.asked) == 2, "the repair is still open"
    world.store.execute("UPDATE jobs SET state='done' WHERE id='job_2'")
    world.time = time.time()
    monkeypatch.setenv("CURATOR_LOOK_BACKS_A_DAY", "2")
    world.looker.tick()
    assert len(world.asked) == 2, "enough for today"
    monkeypatch.setenv("CURATOR_LOOK_BACKS_A_DAY", "3")
    world.looker.tick()
    assert len(world.asked) == 3
