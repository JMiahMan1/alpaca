"""Approved work lands by itself, with real git repositories and a stand-in for GitHub's check results."""
import shutil
import subprocess

import pytest

from curator import landing as landing_module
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
            lambda job_id, why, genuine: self.stopped.append((job_id, why, genuine)),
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
        if "/annotations" in path:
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
    assert world.state == "merged", "the base's own run repeats what this commit has already passed"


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
    assert len(world.sent_back) == 1 and world.state in ("waiting", "checks"), "its checks run once more first"
    for _ in range(4):
        world.later()
    assert world.state == "sent back" and len(world.sent_back) == 2

    world.approve(number=3)
    world.later()
    _job, why, points = world.sent_back[2]
    assert "nothing was changed" in why
    assert points[0].startswith("You finished without a new commit") and "test_x.py:3 assert 1 == 2" in points[0]
    world.approve(number=4)
    world.later()
    assert world.state == "failed"
    assert len(world.sent_back) == 3


def test_work_that_had_nothing_to_repair_lands_when_the_base_is_well_again(world):
    """The base's own fault sent it back. The job rightly changed nothing, and would have gone round for ever."""
    world.runs = "failure"
    for _ in range(4):
        world.later()
    assert world.state == "sent back"
    world.runs = "success"
    world.approve(number=2)
    for _ in range(3):
        world.later()
    assert world.state == "merged" and len(world.sent_back) == 1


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
    # Genuine human decision for changed checks
    assert world.state == "needs a person" and "workflows" in world.stopped[0][1]
    assert world.stopped[0][2] is True, "changed checks stay a genuine person decision"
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
    assert world.state == "failed"
    assert world.stopped and world.stopped[-1][2] is False, "a mechanical landing stop stays recoverable"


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


SUMMARY = "\U0001f3ad Playwright Run Summary"


def browser(*failed, flaky=(), extra=""):
    """What Playwright's 'github' reporter writes: one note for each failure, and a summary that names them all."""
    line = "[{}] \u203a e2e/settings/{}.spec.ts:{}:3 \u203a {} opens"
    notes = [{"annotation_level": "failure", "path": f"services/ui/e2e/settings/{name}.spec.ts", "start_line": at + 9,
              "title": line.format(size, name, at, name), "message": f"Error: {name} is not visible"}
             for size, name, at in (*failed, *flaky)]
    text = "".join(f"  {len(tests)} {word}\n" + "".join(f"    {line.format(size, name, at, name)} \u2500\u2500\n"
                   for size, name, at in tests) for word, tests in (("failed", failed), ("flaky", flaky)) if tests)
    return [*notes, {"annotation_level": "notice", "title": SUMMARY, "message": text + "  219 passed (16.9m)" + extra},
            {"annotation_level": "failure", "path": ".github", "start_line": 460, "message": "Process completed with exit code 1."}]


BLIND = [{"annotation_level": "failure", "path": ".github", "start_line": 460, "message": "Process completed with exit code 1."}]


@pytest.fixture
def suites(world):
    """GitHub with a split browser suite: runs by commit, a list of (check, conclusion, notes)."""
    world.here, world.there, world.asked = [], {}, []

    def github(path):
        world.asked.append(path)
        if "/annotations" in path:
            side, number = path.split("/check-runs/")[1].split("/")[0].rsplit("-", 1)
            return (world.here if side == "here" else world.there[side])[int(number)][2]
        if "/check-runs/" in path:
            return {}
        sha = path.split("/commits/")[1].split("/")[0]
        landing = world.store.fetchone("SELECT merged_sha FROM landings") or {}
        side = "here" if sha == landing.get("merged_sha") else sha
        rows = world.here if side == "here" else world.there.get(sha, [])
        return {"check_runs": [{"id": f"{side}-{n}", "name": name, "conclusion": said,
                                "status": "completed" if said else "in_progress"} for n, (name, said, _) in enumerate(rows)]}

    world.landing.fetch = github
    world.base = git(world.other, "rev-parse", "HEAD")
    return world


def finish(world):
    """First red, once more, red again."""
    world.landing.tick()
    for _ in range(3):
        world.later()


def test_a_test_that_fails_on_the_base_in_another_part_does_not_hold_the_work_up(suites):
    suites.here = [("hermetic (desktop, 4)", "failure", browser(("desktop", "sign-in", 90)))]
    suites.there[suites.base] = [("hermetic (desktop, 2)", "failure", browser(("desktop", "sign-in", 88)))]
    suites.landing.tick()
    suites.later()
    assert suites.state == "merged" and not suites.sent_back, "at once: a second run would show nothing new"
    left_out, = [e["already_red_on_base"] for e in suites.landing._events(suites.job) if e["state"] == "merged"]
    assert left_out == ["[desktop] \u203a e2e/settings/sign-in.spec.ts \u203a sign-in opens"]


def test_only_the_works_own_failure_goes_back_and_it_has_a_name(suites):
    suites.here = [("hermetic (desktop, 4)", "failure", browser(("desktop", "sign-in", 88), ("desktop", "mail", 12)))]
    suites.there[suites.base] = [("hermetic (desktop, 4)", "failure", browser(("desktop", "sign-in", 88)))]
    finish(suites)
    (_, _, (point,)), = suites.sent_back
    assert "mail.spec.ts" in point and "Error: mail is not visible" in point
    assert "sign-in" not in point and "exit code" not in point


def test_a_fault_of_the_base_that_moves_between_screen_sizes_is_left_out_and_written_down(suites):
    """2026-12-26: sign-in-reset failed on tablets on the base and on phones with a change to six Python files."""
    suites.here = [("hermetic (mobile, 1)", "failure", browser(("mobile", "sign-in", 88)))]
    suites.there[suites.base] = [("hermetic (tablet, 1)", "failure", browser(("tablet", "sign-in", 88)))]
    suites.landing.tick()
    suites.later()
    left_out, = [e["already_red_on_base"] for e in suites.landing._events(suites.job) if e["state"] == "merged"]
    assert left_out == ["[mobile] \u203a e2e/settings/sign-in.spec.ts \u203a sign-in opens"]


def test_a_flaky_test_on_the_base_excuses_nothing(suites):
    suites.here = [("hermetic (desktop, 1)", "failure", browser(("desktop", "mail", 12)))]
    suites.there[suites.base] = [("hermetic (desktop, 1)", "failure",
                                  browser(("desktop", "sign-in", 88), flaky=[("desktop", "mail", 12)]))]
    finish(suites)
    assert suites.state == "sent back"


@pytest.mark.parametrize("notes", [
    BLIND,
    browser(("desktop", "sign-in", 88), extra="\n  1 error was not a part of any test, see above for details"),
    [{**note, "message": note["message"].replace("1 failed", "2 failed")} for note in browser(("desktop", "sign-in", 88))],
])
def test_a_check_that_does_not_name_every_failure_is_not_excused_by_a_named_one(suites, notes):
    suites.here = [("hermetic (desktop, 4)", "failure", notes)]
    suites.there[suites.base] = [("hermetic (desktop, 4)", "failure", browser(("desktop", "sign-in", 88)))]
    finish(suites)
    assert suites.state == "sent back" and suites.main() == "start"


def test_ten_notes_may_hide_an_eleventh_failure(suites):
    notes = [{"annotation_level": "failure", "path": "t.py", "start_line": n, "message": f"t.py::test_{n}\nboom"} for n in range(10)]
    suites.here = [("tests", "failure", notes)]
    suites.there[suites.base] = [("tests", "failure", notes[:9])]
    finish(suites)
    assert suites.state == "sent back"


def test_a_cancelled_base_run_is_made_up_for_by_the_commit_before(suites):
    git(suites.other, "pull", "-q", "origin", "main")
    older, suites.base = suites.base, commit(suites.other, "c.txt", "newer\n", "newer")
    git(suites.other, "push", "-q", "origin", "main")
    red = browser(("desktop", "sign-in", 88))
    suites.here = [("hermetic (desktop, 4)", "failure", red)]
    suites.there = {suites.base: [("hermetic (desktop, 4)", "cancelled", BLIND)], older: [("hermetic (desktop, 1)", "failure", red)]}
    suites.landing.tick()
    suites.later()
    assert suites.state == "merged"


def test_without_any_base_run_the_job_is_told_so(suites):
    suites.here = [("hermetic (desktop, 4)", "failure", browser(("desktop", "sign-in", 88)))]
    finish(suites)
    assert "no finished run to compare with" in suites.sent_back[0][2][0] and "sign-in.spec.ts" in suites.sent_back[0][2][0]


def test_a_finished_checks_notes_are_read_once(suites):
    suites.here = [("hermetic (desktop, 4)", "failure", browser(("desktop", "sign-in", 88))), ("docs", None, [])]
    suites.there[suites.base] = [("hermetic (desktop, 4)", "failure", browser(("desktop", "sign-in", 88)))]
    suites.landing.tick()
    for _ in range(4):
        suites.later()
    assert suites.state == "checks" and sum("/annotations" in path for path in suites.asked) == 2


# Together -----------------------------------------------------------------


@pytest.fixture
def three(suites, tmp_path):
    """Three approved pieces of work, each in its own folder with a repository of its own. ``bad`` breaks a test."""
    world, world.jobs, world.bad, world.tried = suites, {"b.txt": suites.job}, set(), []
    for name, text in (("c.txt", "c\n"), ("d.txt", "d\n")):
        world.jobs[name] = another(world, tmp_path, name, text)
    ask = world.landing.fetch

    def github(path):
        if "/check-runs?" in path:
            sha = path.split("/commits/")[1].split("/")[0]
            if sha == (world.store.fetchone("SELECT merged_sha FROM landings WHERE state='checks'") or {}).get("merged_sha"):
                files = set(world.main("ls-tree", "--name-only", "-r", sha).split())
                world.tried.append(sorted(files & set(world.jobs)))
                wrong = files & world.bad
                world.here = [("tests", "failure" if wrong else "success",
                               browser(*(("desktop", name[0], 5) for name in sorted(wrong))) if wrong else [])]
                return {"check_runs": [{"id": f"here-0-{sha}", "name": "tests", "status": "completed",
                                        "conclusion": world.here[0][1]}]}
            return {"check_runs": [{"id": f"{sha}-{n}", "name": name, "conclusion": said, "status": "completed" if said else "queued"}
                                   for n, (name, said, _) in enumerate(world.there.get(sha, []))]}
        if "/check-runs/here-0" in path:
            return world.here[0][2] if "/annotations" in path else {}
        return ask(path)

    world.landing.fetch = github
    world.there[world.base] = [("tests", "success", [])]
    return world


def another(world, tmp_path, name, text, file=None):
    folder = tmp_path / ("work-" + name)
    subprocess.run(["git", "clone", "-q", str(world.remote), str(folder)], check=True, capture_output=True)
    git(folder, "config", "user.name", "T")
    git(folder, "config", "user.email", "t@example.org")
    git(folder, "checkout", "-qb", "job-" + name)
    sha = commit(folder, file or name, text, "work " + name)
    git(folder, "remote", "set-url", "origin", f"https://github.com/{REPO}.git")
    job = "job_" + name[0]
    world.store.execute("INSERT INTO jobs (id, state, base_sha, worktree, privacy, created_at, updated_at)"
                        " SELECT ?, state, base_sha, ?, privacy, created_at, updated_at FROM jobs WHERE id=?",
                        (job, str(folder), world.job))
    world.store.execute("INSERT INTO reviews (job_id, round, decision, diff_sha, created_at)"
                        " VALUES (?,1,'ai_reviewed_committed',?,'9999-01-02')", (job, sha))
    return job


def states(world):
    return {row["job_id"]: row["state"] for row in world.store.fetchall("SELECT job_id, state FROM landings")}


def test_all_waiting_work_lands_with_one_run_of_the_checks(three):
    three.landing.tick()
    assert len(three.main("for-each-ref", "refs/heads/land").splitlines()) == 1
    three.later()
    assert set(states(three).values()) == {"merged"} and three.tried == [["b.txt", "c.txt", "d.txt"]]
    assert set(three.main("ls-tree", "--name-only", "main").split()) >= {"b.txt", "c.txt", "d.txt"}
    assert three.main("rev-parse", "main^1") == three.base, "a check can compare with the base in one step"
    assert not three.main("for-each-ref", "refs/heads/land")


@pytest.mark.parametrize("bad", ["b.txt", "c.txt", "d.txt"])
def test_only_the_one_that_breaks_something_goes_back(three, bad):
    three.bad = {bad}
    three.landing.tick()
    for _ in range(12):
        three.later()
    assert [entry[0] for entry in three.sent_back] == [three.jobs[bad]]
    assert states(three) == {job: "sent back" if name == bad else "merged" for name, job in three.jobs.items()}
    assert bad not in three.main("ls-tree", "--name-only", "main").split()
    assert not three.main("for-each-ref", "refs/heads/land")


def test_work_taken_back_does_not_reach_the_base_with_the_others(three):
    three.landing.tick()
    assert three.landing.take_back(three.jobs["c.txt"])
    assert not three.main("for-each-ref", "refs/heads/land")
    three.later()
    three.later()
    assert states(three)[three.jobs["c.txt"]] == "taken back"
    assert set(three.main("ls-tree", "--name-only", "main").split()) == {"a.txt", "b.txt", "d.txt"}


def test_a_later_review_of_one_stops_what_was_tried_with_it(three):
    three.landing.tick()
    three.store.execute("INSERT INTO reviews (job_id, round, decision, diff_sha, created_at)"
                        " VALUES (?,2,'rejected','','9999-01-03')", (three.jobs["d.txt"],))
    for _ in range(3):
        three.later()
    assert states(three)[three.jobs["d.txt"]] == "reviewed again"
    assert set(three.main("ls-tree", "--name-only", "main").split()) == {"a.txt", "b.txt", "c.txt"}


def test_work_that_clashes_with_other_work_waits_and_then_hears_it_from_the_base(three, tmp_path):
    late = another(three, tmp_path, "z.txt", "not c\n", file="c.txt")
    three.landing.tick()
    assert states(three)[late] == "waiting" and not three.sent_back
    three.later()
    three.later()
    assert [entry[0] for entry in three.sent_back] == [late] and "c.txt" in three.sent_back[0][2][0]
    assert states(three)[three.jobs["c.txt"]] == "merged"


def test_the_bases_own_checks_are_not_waited_for(three):
    three.there[three.base] = [("tests", None, [])]
    three.landing.tick()
    three.later()
    assert set(states(three).values()) == {"merged"}


def test_landing_keeps_to_its_share_of_the_calls(three, monkeypatch):
    monkeypatch.setattr(landing_module, "CALLS_AN_HOUR", 1)
    three.there, three.bad = {}, {"b.txt"}
    three.landing.tick()
    three.later()
    assert len(three.landing._calls) == 1 and set(states(three).values()) == {"checks"}
    three.later(3700)
    assert len(three.landing._calls) == 1, "it goes on when the hour is over"


def test_disjoint_flakes_retry_until_green_instead_of_sending_back(world):
    """Two unrelated one-off flakes on different tests must not count as 'failed twice'."""
    script = [
        ("failure", [{"annotation_level": "failure", "path": "e2e/photo.spec.ts", "start_line": 20, "message": "photo flake"}]),
        ("failure", [{"annotation_level": "failure", "path": "e2e/chat.spec.ts", "start_line": 75, "message": "chat flake"}]),
        ("success", []),
    ]
    seen_shas: dict[str, int] = {}

    def github(path):
        if "/annotations" in path:
            run_id = int(path.split("/check-runs/")[1].split("/")[0])
            return script[run_id - 1][1]
        sha = path.split("/commits/")[1].split("/")[0]
        landing = world.store.fetchone("SELECT merged_sha FROM landings") or {}
        if sha != landing.get("merged_sha"):
            return {"check_runs": [{"id": 99, "name": "hermetic", "status": "completed", "conclusion": "success"}]}
        idx = seen_shas.setdefault(sha, len(seen_shas))
        conclusion = script[min(idx, len(script) - 1)][0]
        return {"check_runs": [{"id": idx + 1, "name": "hermetic", "status": "completed", "conclusion": conclusion}]}

    world.landing.fetch = github
    world.landing.tick()
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("GIT_COMMITTER_DATE", "2030-01-01T00:00:00Z")
        world.later()  # run 1 fails photo.spec.ts -> retry (tries=1)
        assert world.state == "waiting" and not world.sent_back
        world.later()  # pushes run 2
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("GIT_COMMITTER_DATE", "2030-01-02T00:00:00Z")
        world.later()  # run 2 fails chat.spec.ts (different test!) -> retry (tries=2)
        assert world.state == "waiting" and not world.sent_back
        world.later()  # pushes run 3
    world.later()  # run 3 succeeds -> merged!
    assert world.state == "merged" and not world.sent_back


def test_disjoint_flakes_still_cap_at_max_disjoint_retries(world):
    """Even disjoint flakes stop retrying after MAX_DISJOINT_RETRIES so a broken repo cannot loop forever."""
    seen_shas: dict[str, int] = {}

    def github(path):
        if "/annotations" in path:
            run_id = int(path.split("/check-runs/")[1].split("/")[0])
            return [{"annotation_level": "failure", "path": f"e2e/flake_{run_id}.spec.ts", "start_line": 1, "message": f"flake {run_id}"}]
        sha = path.split("/commits/")[1].split("/")[0]
        landing = world.store.fetchone("SELECT merged_sha FROM landings") or {}
        if sha != landing.get("merged_sha"):
            return {"check_runs": [{"id": 99, "name": "hermetic", "status": "completed", "conclusion": "success"}]}
        idx = seen_shas.setdefault(sha, len(seen_shas))
        return {"check_runs": [{"id": idx + 1, "name": "hermetic", "status": "completed", "conclusion": "failure"}]}

    world.landing.fetch = github
    world.landing.tick()
    for day in range(1, 10):
        with pytest.MonkeyPatch.context() as patch:
            patch.setenv("GIT_COMMITTER_DATE", f"2030-01-0{day}T00:00:00Z")
            world.later()
        if world.state == "sent back":
            break
    assert world.state == "sent back"
    assert len(seen_shas) == landing_module.MAX_DISJOINT_RETRIES + 1


def test_work_with_unrelated_history_is_stopped_not_retried(world, tmp_path):
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main", str(unrelated)], check=True, capture_output=True)
    git(unrelated, "config", "user.name", "T")
    git(unrelated, "config", "user.email", "t@example.org")
    sha = commit(unrelated, "other.txt", "elsewhere\n", "unrelated work")
    git(unrelated, "remote", "add", "origin", f"https://github.com/{REPO}.git")
    world.store.execute("UPDATE jobs SET worktree=? WHERE id=?", (str(unrelated), world.job))
    world.store.execute("UPDATE reviews SET diff_sha=? WHERE job_id=?", (sha, world.job))
    world.landing.tick()
    assert world.state == "needs a person"
    assert world.stopped and world.stopped[0][0] == world.job
    assert "history" in world.stopped[0][1].lower()
    assert world.stopped[0][2] is True, "unrelated history stays a genuine person decision"
    assert not world.sent_back
    events = len(world.landing._events(world.job))
    world.later()
    assert world.state == "needs a person"
    assert len(world.landing._events(world.job)) == events

def test_work_with_unrelated_history_lands_as_a_patch(world, tmp_path):
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main", str(unrelated)], check=True, capture_output=True)
    git(unrelated, "config", "user.name", "T")
    git(unrelated, "config", "user.email", "t@example.org")
    base_sha = commit(unrelated, "base.txt", "base\n", "base work")
    sha = commit(unrelated, "other.txt", "elsewhere\n", "unrelated work")
    git(unrelated, "remote", "add", "origin", f"https://github.com/{REPO}.git")
    world.store.execute("UPDATE jobs SET worktree=?, base_sha=? WHERE id=?", (str(unrelated), base_sha, world.job))
    world.store.execute("UPDATE reviews SET diff_sha=? WHERE job_id=?", (sha, world.job))
    world.landing.tick()
    assert world.state == "checks", (world.sent_back, world.stopped)
    assert not world.stopped
    assert not world.sent_back
