"""Approved work lands by itself, with real git repositories and a stand-in for GitHub's check results."""
import shutil
import subprocess

import pytest

from curator.landing import LOOK_S, NO_CHECKS_S, Landing, repositories
from tests.test_curator_reviewer import add_job, make_store

REPO = "someone/thing"


def git(folder, *args):
    return subprocess.run(["git", *args], cwd=folder, capture_output=True, text=True, check=True).stdout.strip()


def commit(folder, name, text, message="change"):
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    git(folder, "add", "-A")
    git(folder, "commit", "-qm", message)
    return git(folder, "rev-parse", "HEAD")


class World:
    def __init__(self, tmp_path):
        self.remote, self.other, self.work = (tmp_path / name for name in ("remote.git", "other", "work"))
        subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(self.remote)], check=True)
        for folder in (self.other, self.work):
            subprocess.run(["git", "clone", "-q", str(self.remote), str(folder)], check=True, capture_output=True)
            git(folder, "config", "user.name", "T")
            git(folder, "config", "user.email", "t@example.org")
            if folder is self.other:
                git(folder, "checkout", "-qb", "main")
                commit(folder, "a.txt", "one\n", "start")
                git(folder, "push", "-q", "origin", "main")
        git(self.work, "checkout", "-qb", "job")
        self.sha = commit(self.work, "b.txt", "new\n", "the work")
        git(self.work, "remote", "set-url", "origin", f"https://github.com/{REPO}.git")
        self.store = make_store(tmp_path)
        self.job = add_job(self.store, state="done", worktree=str(self.work))
        self.runs, self.base_runs, self.time = "success", "success", 1000.0
        self.sent_back, self.stopped = [], []
        self.landing = Landing(
            self.store, lambda job, why, points: self.sent_back.append((job["id"], why, points)),
            lambda job_id, why: self.stopped.append((job_id, why)),
            fetch=self.github, address=lambda _repo: str(self.remote), now=lambda: self.time,
        )
        self.landing.tick()  # switched on: notes the time
        self.approve()

    def approve(self, decision="ai_reviewed_committed", number=1):
        self.store.execute(
            "INSERT INTO reviews (job_id, round, decision, diff_sha, created_at) VALUES (?,?,?,?,'9999-01-01')",
            (self.job, number, decision, self.sha),
        )

    def github(self, path):
        if path.endswith("/annotations"):
            return [{"annotation_level": "failure", "path": "test_x.py", "start_line": 3, "message": "assert 1 == 2"}]
        sha = path.split("/commits/")[1].split("/")[0]
        landing = self.store.fetchone("SELECT merged_sha FROM landings") or {}
        said = self.runs if sha == landing.get("merged_sha") else self.base_runs
        if said is None:
            return {"check_runs": []}
        done = said != "running"
        return {"check_runs": [{"id": 1, "name": "tests", "status": "completed" if done else "in_progress",
                                "conclusion": said if done else None}]}

    def later(self, seconds=LOOK_S + 1):
        self.time += seconds
        self.landing.tick()

    @property
    def state(self):
        return self.store.fetchone("SELECT state FROM landings")["state"]

    def main(self, *args):
        return git(self.remote, *(args or ("log", "--format=%s", "main")))


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setenv("CURATOR_LANDING", f"{REPO}:main")
    return World(tmp_path)


def test_green_work_reaches_the_base_and_leaves_nothing_behind(world):
    world.landing.tick()
    assert world.state == "checks"
    assert world.main("log", "-1", "--format=%s", "main") == "start", "nothing lands before the checks"
    world.later()
    assert world.state == "merged"
    assert "the work" in world.main() and world.main("show", "main:b.txt") == "new"
    assert world.main("for-each-ref", "--format=%(refname:short)") == "main"
    assert git(world.work, "status", "--porcelain") == "" and git(world.work, "rev-parse", "HEAD") == world.sha
    assert len(git(world.work, "worktree", "list").splitlines()) == 1
    world.later()
    assert world.state == "merged" and not world.sent_back


def test_it_waits_for_running_checks(world):
    world.runs = "running"
    world.landing.tick()
    world.later()
    assert world.state == "checks"
    world.runs, world.base_runs = "success", "running"
    world.later()
    assert world.state == "checks", "a push now would stop the checks of the base"
    world.base_runs = "success"
    world.later()
    assert world.state == "merged"


def test_a_base_that_moved_is_merged_and_checked_again(world):
    world.landing.tick()
    first = world.store.fetchone("SELECT merged_sha FROM landings")["merged_sha"]
    commit(world.other, "c.txt", "somebody else\n", "faster")
    git(world.other, "push", "-q", "origin", "main")
    world.later()
    assert world.state in ("waiting", "checks")
    world.later()
    world.later()
    assert world.state == "merged"
    assert world.store.fetchone("SELECT merged_sha FROM landings")["merged_sha"] != first
    assert {"faster", "the work"} <= set(world.main().splitlines())


def test_red_runs_once_more_and_then_goes_back_to_the_job(world):
    world.runs = "failure"
    world.landing.tick()
    world.later()
    assert world.state in ("waiting", "checks") and not world.sent_back
    world.later()
    world.later()
    assert world.state == "sent back"
    (job_id, why, points), = world.sent_back
    assert job_id == world.job and "twice" in why
    assert "test_x.py:3 assert 1 == 2" in points[0]
    assert world.main() == "start" and world.main("for-each-ref", "--format=%(refname:short)") == "main"


def test_the_second_try_gets_checks_from_a_github_that_looks_at_paths(world):
    """With `paths:` in a workflow, a push over a branch starts checks only for files that differ from what was there."""
    hook, heard = world.remote / "hooks" / "post-receive", world.remote / "heard"
    hook.write_text(
        "#!/bin/sh\nwhile read old new ref; do case $ref in refs/heads/land/*) ;; *) continue;; esac\n"
        "case $new in *[!0]*) ;; *) continue;; esac\n"
        "case $old in *[!0]*) git diff --quiet $old $new && continue;; esac\necho $new >> heard\ndone\n", encoding="utf-8")
    hook.chmod(0o755)
    ask = world.github

    def github(path):
        sha = path.split("/commits/")[-1].split("/")[0]
        mine = sha == (world.store.fetchone("SELECT merged_sha FROM landings") or {}).get("merged_sha")
        return {"check_runs": []} if mine and sha not in heard.read_text().split() else ask(path)

    world.landing.fetch, world.runs = github, "failure"
    world.landing.tick()
    world.later()  # red once
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("GIT_COMMITTER_DATE", "2030-01-01T00:00:00Z")  # a new commit with the same files
        world.later()
    assert len(heard.read_text().split()) == 2, "the second push was heard as well"
    world.runs = "success"
    world.later()
    assert world.state == "merged" and not world.stopped


def test_finishing_without_a_change_is_not_finished(world):
    """A model that got the work back changed nothing, said it was done, and the same commit was approved again."""
    world.runs = "failure"
    for _ in range(4):
        world.later()
    assert world.state == "sent back" and len(world.sent_back) == 1
    world.later()
    assert len(world.sent_back) == 1, "not again before the job came back"

    world.approve(number=2)
    world.store.execute("UPDATE jobs SET state='running'")
    world.later()
    assert len(world.sent_back) == 1, "a job at work is left alone"
    world.store.execute("UPDATE jobs SET state='done'")
    world.later()
    _job, why, points = world.sent_back[1]
    assert "nothing was changed" in why
    assert points[0].startswith("You finished without a new commit") and "test_x.py:3 assert 1 == 2" in points[0]

    world.approve(number=3)
    world.later()
    assert len(world.sent_back) == 3 and world.sent_back[2][2] == points, "the same words, not piled up"
    world.approve(number=4)
    world.later()
    assert world.state == "needs a person" and "3 times" in world.stopped[0][1]
    assert len(world.sent_back) == 3


def test_a_new_commit_after_going_back_is_landed(world):
    world.runs = "failure"
    for _ in range(4):
        world.later()
    world.sha, world.runs = commit(world.work, "b.txt", "repaired\n", "the repair"), "success"
    world.approve(number=2)
    world.later()
    world.later()
    assert world.state == "merged" and world.main("show", "main:b.txt") == "repaired"


def test_a_conflict_goes_back_and_names_the_file(world):
    commit(world.other, "b.txt", "theirs\n", "same file")
    git(world.other, "push", "-q", "origin", "main")
    world.landing.tick()
    assert world.state == "sent back" and "b.txt" in world.sent_back[0][2][0]
    assert git(world.work, "status", "--porcelain") == ""


def test_changed_checks_wait_for_a_person(world):
    world.sha = commit(world.work, ".github/workflows/test.yml", "on: push\n")
    world.approve(number=2)
    world.landing.tick()
    assert world.state == "needs a person" and "workflows" in world.stopped[0][1]
    assert world.main() == "start"


def test_no_checks_never_counts_as_green(world):
    """GitHub sometimes overlooks a push: it is sent once more, as a new commit, before a person is asked."""
    world.runs = None
    world.landing.tick()
    first = world.store.fetchone("SELECT merged_sha FROM landings")["merged_sha"]
    world.later()
    assert world.state == "checks"
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("GIT_COMMITTER_DATE", "2030-01-01T00:00:00Z")
        world.later(NO_CHECKS_S)
        assert not world.stopped
        world.later()
    assert world.state == "checks"
    assert world.store.fetchone("SELECT merged_sha FROM landings")["merged_sha"] != first
    world.later(NO_CHECKS_S + 1)
    assert world.state == "needs a person" and "twice" in world.stopped[0][1]


def test_an_overlooked_push_lands_by_itself_the_second_time(world):
    world.runs = None
    world.landing.tick()
    world.later(NO_CHECKS_S + 1)
    world.runs = "success"
    world.later()
    world.later()
    assert world.state == "merged" and not world.stopped


@pytest.mark.parametrize("decision", ["rejected", "ai_issues_found", "accepted_with_fixes"])
def test_a_later_review_stops_it(world, decision):
    world.landing.tick()
    world.approve(decision, 2)
    world.later()
    assert world.state == "reviewed again" and world.main() == "start"


def test_work_that_went_on_is_not_landed_unreviewed(world):
    world.landing.tick()
    commit(world.work, "b.txt", "not reviewed\n")
    world.later()
    assert world.state == "reviewed again" and world.main() == "start"


def test_a_repository_that_is_not_named_is_left_alone(world, monkeypatch):
    monkeypatch.setenv("CURATOR_LANDING", "someone/else:main")
    world.landing.tick()
    assert world.state == "not here"
    monkeypatch.setenv("CURATOR_LANDING", "")
    assert repositories() == {}


def test_a_network_fault_is_tried_again(world):
    fetch, world.landing.fetch = world.landing.fetch, lambda _path: (_ for _ in ()).throw(OSError("offline"))
    world.landing.tick()
    world.later()
    assert world.state == "checks"
    world.landing.fetch = fetch
    world.later()
    assert world.state == "merged"


def test_older_approvals_are_not_landed(tmp_path, monkeypatch):
    monkeypatch.setenv("CURATOR_LANDING", f"{REPO}:main")
    world = World(tmp_path)
    world.store.execute("UPDATE reviews SET created_at='2000-01-01'")
    world.landing.tick()
    assert world.store.fetchone("SELECT * FROM landings") is None


def test_a_person_can_take_approved_work_back_until_it_is_merged(world):
    world.landing.tick()
    assert world.landing.on_the_way(world.job) == "checks"
    assert world.landing.take_back(world.job)
    world.later()
    world.later()
    assert world.state == "taken back" and world.main("log", "-1", "--format=%s", "main") == "start"
    assert world.main("for-each-ref", "--format=%(refname:short)") == "main", "its branch is gone too"
    assert not world.landing.take_back(world.job) and not world.sent_back


def test_work_taken_back_in_the_middle_of_a_pass_is_not_pushed(world):
    world.landing.tick()
    row = dict(world.store.fetchone("SELECT * FROM landings"))
    assert world.landing.take_back(world.job)
    world.time += LOOK_S + 1
    world.landing._guarded(row, world.landing._look)  # the pass read its list before
    assert world.state == "taken back"


def test_merged_work_can_not_be_taken_back(world):
    world.landing.tick()
    world.later()
    assert world.state == "merged" and world.landing.on_the_way(world.job) == "" and not world.landing.take_back(world.job)


def test_finished_work_whose_folder_is_gone_does_not_hold_up_the_others(world):
    """Its place was held for hours: there was no folder to delete the branch from, and every pass failed there."""
    world.landing.tick()
    world.runs = "running"
    world.approve("accepted_with_fixes", 2)
    shutil.rmtree(world.work)
    world.later()
    assert world.state == "reviewed again"
    assert world.main("for-each-ref", "--format=%(refname:short)") == "main"


def test_a_red_check_log_names_the_failing_test_and_its_last_lines(world):
    """A red check's log is read: the fix-up carries the failing test names and the last 60 lines."""
    world.runs = "failure"
    base_github = world.github

    def github(path):
        if path.endswith("/check-runs/1"):
            return {"id": 1, "name": "tests",
                    "output": {"text": "FAILED tests/test_widget.py::test_spinner\nTraceback (most recent call last): boom"}}
        return base_github(path)

    world.landing.fetch = github
    world.landing.tick()
    world.later()  # red once -> waiting (tries=1)
    world.later()  # re-merged -> checks
    world.later()  # red again -> sent back
    assert world.state == "sent back"
    (job_id, why, points), = world.sent_back
    assert job_id == world.job and "twice" in why
    assert "tests/test_widget.py::test_spinner" in points[0]
    assert "Traceback (most recent call last): boom" in points[0]
    assert "test_x.py:3 assert 1 == 2" in points[0]


def test_a_check_that_is_red_on_the_base_too_goes_on_to_the_merge(world):
    """Every red check red on the base is not this job's fault: the work goes on to its merge."""
    world.runs = "failure"
    world.base_runs = "failure"
    world.landing.tick()
    world.later()  # red once -> waiting (tries=1)
    world.later()  # re-merged -> checks
    world.later()  # red again -> all red checks red on base: go on
    assert world.state == "merged"
    row = world.store.fetchone("SELECT detail FROM landings")
    assert "already red on the base: tests" in str(row["detail"])
    assert not world.sent_back
    assert "the work" in world.main() and world.main("show", "--format=%s", "main:b.txt") == "new"


def test_a_check_red_on_the_base_runs_attempts_the_back_only_for_this_job(world):
    """A red check this job owns goes back with only that check's points."""
    world.runs = "failure"
    world.base_runs = "success"
    base_github = world.github

    def github(path):
        if path.endswith("/check-runs/1"):
            return {"id": 1, "name": "tests",
                    "output": {"text": "FAILED tests/test_widget.py::test_spinner\nTraceback (most recent call last): boom"}}
        return base_github(path)

    world.landing.fetch = github
    world.landing.tick()
    world.later()  # waiting (tries=1)
    world.later()  # re-merged -> checks
    world.later()  # sent back
    assert world.state == "sent back"
    (job_id, why, points), = world.sent_back
    assert job_id == world.job and "twice" in why
    assert "tests/test_widget.py::test_spinner" in points[0]
