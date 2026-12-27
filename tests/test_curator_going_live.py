"""Merged work goes live by itself: only when GitHub is clean, once, and never blaming the wrong job."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from curator import going_live
from curator.going_live import AGAIN_S, LOOK_S, NEW_FAULTS, SETTLE_S, GoingLive, deploy_command, judge
from curator.store import Store

REPO, BASE = "someone/things", "main"
A, B = "a" * 40, "b" * 40


def _run(name, sha, conclusion, branch=BASE, at="1", **more):
    return dict(id=7, name=name, head_sha=sha, head_branch=branch, conclusion=conclusion, event="push", created_at=at, html_url="there", **more)


@pytest.mark.parametrize(("runs", "verdict"), [
    ([], "pending"),
    ([_run("unit", B, "success")], "green"),
    ([_run("unit", B, None)], "pending"),
    ([_run("unit", B, "cancelled")], "pending"),
    ([_run("unit", B, "failure")], "red"),
    # Only documents changed: the browser tests did not run again, and the newest ones were red or not finished.
    ([_run("docs", B, "success", at="2"), _run("browser", A, "failure")], "red"),
    ([_run("docs", B, "success", at="2"), _run("browser", A, None)], "pending"),
    ([_run("docs", B, "success", at="2"), _run("browser", A, "success")], "green"),
    # The same commit was green before it was pushed; its second run was stopped.
    ([_run("browser", B, "cancelled", at="2"), _run("browser", B, "success", branch="land/job_1")], "green"),
    # Other branches say nothing about this one.
    ([_run("unit", B, "success"), _run("browser", A, "failure", branch="feature")], "green"),
])
def test_what_the_checks_say(runs, verdict):
    assert judge(runs, BASE, B)[0] == verdict


@pytest.fixture
def place(tmp_path, monkeypatch):
    monkeypatch.setenv("CURATOR_LANDING", f"{REPO}:{BASE}")
    monkeypatch.setenv("CURATOR_DEPLOY_SOMEONE_THINGS", "put-live things")
    store = Store(tmp_path / "curator.db")

    class Place:
        clock, runs, ends, head = 10_000.0, [_run("unit", B, "success")], (0, "fine"), B
        deploys, repairs, told = [], [], []

        def fetch(self, path):
            if path.endswith("/jobs?per_page=100"):
                return dict(jobs=[dict(id=1, conclusion="failure"), dict(id=2, conclusion="success")])
            if path.endswith("/annotations"):
                return [dict(path="e2e/a.spec.ts", start_line=5, title="opens", message="not there", annotation_level="failure"),
                        dict(path=".github", start_line=1, title="", message="Process completed with exit code 1.", annotation_level="failure")]
            return dict(workflow_runs=self.runs)

        def run(self, command, timeout):
            self.deploys.append(command)
            return self.ends

        def repair(self, repo, base, head, title, brief):
            self.repairs.append((head, title, brief))
            return "job_repair"

        def look(self, times=1, wait=LOOK_S):
            for _ in range(times):
                self.clock += wait
                self.goer().tick()

        def goer(self):  # a new one each time: a restart forgets nothing
            return GoingLive(store, self.repair, lambda repo, why: self.told.append(why), fetch=self.fetch, run=self.run,
                             head=lambda repo, base: self.head, now=lambda: self.clock)

    here = Place()
    here.deploys, here.repairs, here.told, here.store = [], [], [], store
    yield here
    store.close()


def test_a_clean_commit_goes_live_once(place):
    place.look()
    assert not place.deploys, "workflows may still appear"
    place.look(3)
    assert place.deploys == [["put-live", "things", B]]
    place.head, place.runs = A, [_run("unit", A, "success")]
    place.look(3)
    assert [one[-1] for one in place.deploys] == [B, A]
    assert LOOK_S > SETTLE_S


def test_without_a_command_nothing_happens(place, monkeypatch):
    monkeypatch.delenv("CURATOR_DEPLOY_SOMEONE_THINGS")
    place.look(3)
    assert not place.deploys and not place.repairs and deploy_command(REPO) == []


def test_red_checks_become_one_job_that_names_the_test(place):
    place.runs = [_run("browser", B, "failure")]
    place.look(4)
    assert not place.deploys and len(place.repairs) == 1
    head, title, brief = place.repairs[0]
    assert head == B and "main" in title and "e2e/a.spec.ts:5 opens not there" in brief and "exit code" not in brief


def test_a_run_without_the_browser_tests_does_not_hide_that_they_are_red(place):
    # place.fetch answers with a failed and a passed job; here the browser tests were skipped.
    whole = place.fetch
    place.fetch = lambda path: dict(jobs=[dict(id=1, conclusion="success"), dict(id=2, conclusion="skipped")]) if "/runs/7/jobs" in path else whole(path)
    place.runs = [_run("browser", B, "success", branch="land/abc", at="2"), _run("unit", B, "success", at="3"),
                  _run("browser", A, "failure") | dict(id=8)]
    place.look(4)
    assert not place.deploys and len(place.repairs) == 1
    place.head, place.runs = A, [one if one["head_sha"] == B else one | dict(conclusion="success") for one in place.runs] + [_run("unit", A, "success", at="4")]
    place.look(3)
    assert [one[-1] for one in place.deploys] == [A]


def test_two_repairs_that_did_not_help_are_told_to_a_person(place):
    place.runs = [_run("browser", B, "failure")]
    for number in range(8):
        place.head = f"{number}" * 40
        place.runs = [_run("browser", place.head, "failure")]
        place.look(3)
    assert len(place.repairs) == 2 and len(place.told) == 1


def test_checks_that_never_finish_are_told_once(place):
    place.runs = [_run("unit", B, None)]
    place.look(60)
    assert not place.deploys and len(place.told) == 1


def test_a_brief_carries_no_words_of_the_logs():
    said = going_live.outline("NEW FAULT gateway: ERROR services.gateway.mail: no login for someone@home.org at http://a:b@home.org ValueError routes/mail.py:88")
    assert said == "gateway: ERROR services.gateway.mail ValueError routes/mail.py:88"
    assert going_live.outline("NEW FAULT gateway: plain message without error or file") == ""


def test_unactionable_new_faults_tell_a_person_instead_of_opening_a_blank_job(place):
    place.ends = (NEW_FAULTS, "ok\nNEW FAULT gateway: plain message\nNEW FAULT music_assistant: nothing named\n")
    place.look(4)
    assert len(place.deploys) == 1
    assert not place.repairs
    assert len(place.told) == 1


def test_no_second_repair_while_one_is_open(place):
    place.runs = [_run("browser", B, "failure")]
    place.look(2)
    place.store.execute("INSERT INTO jobs (id, worktree, branch, privacy, kind, state, created_at, updated_at)"
                        " VALUES ('job_repair', '/w', 'b', 'dev', 'k', 'running', 'x', 'x')")
    place.head, place.runs = A, [_run("browser", A, "failure")]
    place.look(3)
    assert len(place.repairs) == 1
    place.store.execute("UPDATE jobs SET state='done' WHERE id='job_repair'")
    place.look()
    assert len(place.repairs) == 2


def test_a_failed_deploy_is_tried_three_times_and_then_told(place):
    place.ends = (1, "[FAIL] no answer")
    place.look(3, wait=AGAIN_S + 1)
    assert not place.told
    place.look(4, wait=AGAIN_S + 1)
    assert len(place.deploys) == 3 and len(place.told) == 1 and "no answer" in place.told[0]


def test_new_faults_in_the_logs_are_live_and_repaired(place):
    place.ends = (NEW_FAULTS, "ok\nNEW FAULT gateway: KeyError\n")
    place.look(4)
    assert len(place.deploys) == 1 and len(place.repairs) == 1 and "gateway: KeyError" in place.repairs[0][2]


def _script():
    spec = importlib.util.spec_from_file_location("put_live", Path(going_live.__file__).parents[1] / "scripts/live/put_live.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_services_come_from_the_deploy_scripts_own_comparison():
    said = "[WARN] Caddyfile changed since the running version; adding caddy to the deploy.\n[WARN] Changed but not deployed: ui, gateway, tools\n"
    assert _script().services_to_deploy(said + "\n[OK] Dry run complete; nothing", set(["ui", "gateway", "caddy"])) == ["ui", "gateway", "caddy"]
    assert _script().services_to_deploy("[OK] Dry run complete; nothing", set(["ui"])) == []
    script = _script()
    for unknown in ("", "[WARN] The host's running commit is not known in this checkout\n[OK] Dry run complete"):
        with pytest.raises(script.NotLive):
            script.services_to_deploy(unknown, set(["ui"]))


def test_only_faults_that_were_not_there_count(capsys):
    script = _script()
    assert script.new_faults(set(["a", "b"]), set(["b"])) == 0
    assert script.new_faults(set(["a"]), set(["a", "c"])) == NEW_FAULTS == 3
    assert "NEW FAULT c" in capsys.readouterr().out
