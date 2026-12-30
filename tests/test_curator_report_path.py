"""A worker is told where its report goes, inside its worktree and out of git."""
import subprocess

from curator.supervisor import REPORT_DIR, WorkerReport, _exclude_from_git, report_instructions, worker_report_path


def test_the_report_lives_in_the_worktree():
    job = {"id": "job_abc", "worktree": "/w/SharedLLM"}
    assert str(worker_report_path(job)) == f"/w/SharedLLM/{REPORT_DIR}/job_abc.json"
    assert str(worker_report_path({"id": "job_abc"})).endswith("data/curator/jobs/job_abc/report.json")


def test_the_prompt_names_the_report_path_and_every_key_verification_reads():
    text = report_instructions("/w/x/.curator-reports/job_abc.json")
    assert "/w/x/.curator-reports/job_abc.json" in text
    for key in ("commit_sha", "test_counts", "checklist", "background_processes", "ended_because", "Do not push"):
        assert key in text
    assert report_instructions("") == ""


def test_a_report_written_as_told_passes_loading(tmp_path):
    path = tmp_path / "r.json"
    path.write_text('{"commit_sha": "abc", "test_counts": {"pytest": 3}, '
                    '"checklist": [{"item": "a", "status": "done", "evidence": "t"}], '
                    '"background_processes": [], "ended_because": "complete"}')
    report = WorkerReport.load(path)
    assert report.commit_sha == "abc" and report.checklist_accounted()


def test_the_report_folder_is_kept_out_of_git(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    _exclude_from_git(str(tmp_path), REPORT_DIR)
    _exclude_from_git(str(tmp_path), REPORT_DIR)
    (tmp_path / REPORT_DIR).mkdir()
    (tmp_path / REPORT_DIR / "job.json").write_text("{}")
    status = subprocess.run(["git", "-C", str(tmp_path), "status", "--porcelain"], capture_output=True, text=True).stdout
    assert status == ""
    assert (tmp_path / ".git/info/exclude").read_text().count(f"/{REPORT_DIR}/") == 1


def test_exclude_from_git_untracks_report_files_committed_by_an_earlier_attempt(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    reports = tmp_path / REPORT_DIR
    reports.mkdir()
    (reports / "report.json").write_text("{}")
    subprocess.run(["git", "-C", str(tmp_path), "add", "-f", REPORT_DIR], check=True)
    subprocess.run(
        ["git", "-C", str(tmp_path), "-c", "user.email=test@example.com", "-c", "user.name=Test", "commit", "-q", "-m", "seed"],
        check=True,
    )
    assert subprocess.run(["git", "-C", str(tmp_path), "ls-files", REPORT_DIR], capture_output=True, text=True).stdout.strip()

    _exclude_from_git(str(tmp_path), REPORT_DIR)

    listed = subprocess.run(["git", "-C", str(tmp_path), "ls-files", REPORT_DIR], capture_output=True, text=True).stdout.strip()
    assert listed == ""
    assert (reports / "report.json").exists()


def test_a_report_with_wrong_shapes_never_crashes_the_job(tmp_path):
    import json

    path = tmp_path / "report.json"
    path.write_text(json.dumps({
        "files_changed": 12, "remaining_issues": "one thing left", "checklist": ["done", {"item": 1}],
        "test_counts": 40, "background_processes": True,
    }), encoding="utf-8")
    report = WorkerReport.load(path)
    assert report is not None
    assert report.files_changed == [] and report.background_processes == [] and report.test_counts == {}
    assert report.remaining_issues == ["one thing left"]
    # Kept as written, so a bare "done" still counts as not proven.
    assert report.checklist == ["done", {"item": 1}] and report.checklist_accounted() is False
