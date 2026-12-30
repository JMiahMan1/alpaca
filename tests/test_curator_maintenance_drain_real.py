"""Real-service maintenance drain tests (brief).

Runs the actual curator service as a separate process on a temporary database
and port, with a fake worker command that writes a line to a file every 0.2s.
"""
from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.own_service

ROOT = Path(__file__).resolve().parents[1]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_http(port: int, timeout: float = 20.0) -> None:
    import urllib.request

    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as r:
                if r.status == 200:
                    return
        except Exception as e:
            last = e
            time.sleep(0.2)
    raise RuntimeError(f"service did not start: {last}")


def _request(port: int, method: str, path: str, body: dict | None = None) -> dict:
    import urllib.error
    import urllib.request

    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=data,
        method=method,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return {"_status": e.code, "_body": json.loads(e.read().decode() or "{}")}


def _init_git_repo(path: Path) -> None:
    subprocess.run(["git", "init", "-b", "main"], cwd=path, check=True, capture_output=True, text=True)
    subprocess.run(["git", "config", "user.email", "t@t.local"], cwd=path, check=True, capture_output=True, text=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=path, check=True, capture_output=True, text=True)
    (path / "README.md").write_text("hello\n")
    subprocess.run(["git", "add", "README.md"], cwd=path, check=True, capture_output=True, text=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=path, check=True, capture_output=True, text=True)


def _make_worker_script(tmp: Path) -> Path:
    script = tmp / "worker.py"
    script.write_text(
        "import time, signal, sys\n"
        "signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))\n"
        "i=0\n"
        "while True:\n"
        "    i+=1\n"
        "    with open('progress.txt','a') as f:\n"
        "        f.write(str(i)+'\\n')\n"
        "        f.flush()\n"
        "    time.sleep(0.2)\n"
    )
    return script


def _start_service(tmp: Path, *, db: Path, worker: Path, extra_env: dict[str, str] | None = None) -> tuple[subprocess.Popen, int]:
    port = _free_port()
    env = os.environ.copy()
    env.update(
        {
            "CURATOR_DB": str(db),
            "CURATOR_BRIEF_DIR": str(tmp / "briefs"),
            "CURATOR_JOBS_DIR": str(tmp / "jobs"),
            "CURATOR_WORKER_COMMAND": f"{sys.executable} -u {worker}",
            "CURATOR_WORKTREE_ROOTS": str(tmp),
            "CURATOR_SWEEP_S": "0",
            "CURATOR_WATCHDOG_S": "1",
            "CURATOR_AVAILABILITY_S": "0",
            "CURATOR_REMINDER_POLL_S": "0",
            "PYTHONUNBUFFERED": "1",
            "CURATOR_TOKEN": "",
        }
    )
    if extra_env:
        env.update(extra_env)
    (tmp / "briefs").mkdir(parents=True, exist_ok=True)
    (tmp / "jobs").mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-c",
        (
            "from curator.server import create_app; import uvicorn; "
            f"uvicorn.run(create_app(), host='127.0.0.1', port={port}, log_level='warning')"
        ),
    ]
    proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        _wait_http(port)
    except Exception:
        proc.kill()
        out, _ = proc.communicate(timeout=5)
        raise RuntimeError(f"service failed to start: {out[-2000:]}") from None
    return proc, port


def _submit_job(port: int, worktree: Path, brief: Path, name: str = "job") -> str:
    body = {
        "worktree": str(worktree),
        "brief_path": str(brief),
        "title": name,
        "kind": "backend_agentic", "privacy": "dev",
        "lane": 2,
    }
    res = _request(port, "POST", "/api/jobs", body)
    assert "job_id" in res, res
    return str(res["job_id"])


def _wait_for_lines(progress: Path, n: int = 3, timeout: float = 15.0) -> list[str]:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if progress.exists():
            lines = [line for line in progress.read_text().splitlines() if line.strip()]
            if len(lines) >= n:
                return lines
        time.sleep(0.1)
    raise AssertionError(f"progress file did not reach {n} lines: {progress.read_text() if progress.exists() else '<missing>'}")


def _job(port: int, job_id: str) -> dict:
    return _request(port, "GET", f"/api/jobs/{job_id}")


def _wait_job_state(port: int, job_id: str, states: set[str], timeout: float = 20.0) -> dict:
    deadline = time.time() + timeout
    last = {}
    while time.time() < deadline:
        last = _job(port, job_id)
        if str(last.get("state")) in states:
            return last
        time.sleep(0.2)
    raise AssertionError(f"job {job_id} not in {states}: {last}")


def _stop_service(proc: subprocess.Popen) -> tuple[int, str]:
    proc.send_signal(signal.SIGTERM)
    try:
        out, _ = proc.communicate(timeout=45)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, _ = proc.communicate(timeout=5)
    return proc.returncode, out or ""


def _make_worktree(tmp: Path, name: str) -> tuple[Path, Path]:
    wt = tmp / name
    wt.mkdir()
    _init_git_repo(wt)
    brief = tmp / "briefs" / f"{name}.md"
    brief.parent.mkdir(parents=True, exist_ok=True)
    brief.write_text(f"# {name}\nDo the thing.\n")
    return wt, brief


def _worker_pid_for_job(db: Path, job_id: str) -> int | None:
    import sqlite3
    conn = sqlite3.connect(str(db))
    try:
        row = conn.execute(
            "SELECT process_group FROM attempts WHERE job_id=? ORDER BY started_at DESC LIMIT 1",
            (job_id,),
        ).fetchone()
        return int(row[0]) if row and row[0] else None
    finally:
        conn.close()


def _ps_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def test_1_drain_stops_worker_commits_wip_and_queues(tmp_path: Path) -> None:
    worker = _make_worker_script(tmp_path)
    db = tmp_path / "curator.db"
    proc, port = _start_service(tmp_path, db=db, worker=worker, extra_env={"CURATOR_DRAIN_SECONDS": "2"})
    try:
        wt, brief = _make_worktree(tmp_path, "wt1")
        job_id = _submit_job(port, wt, brief, "job1")
        _wait_job_state(port, job_id, {"running"})
        _wait_for_lines(wt / "progress.txt", 3)

        drain = _request(port, "POST", "/api/maintenance/drain", {"minutes": 1, "reason": "test", "after_restart": "resume"})
        assert drain.get("active") is True

        # wait past deadline (2s) + margin
        job = _wait_job_state(port, job_id, {"queued"}, timeout=20)
        assert job["state"] == "queued"

        # worker process is gone
        pid = _worker_pid_for_job(db, job_id)
        assert pid is not None
        deadline = time.time() + 10
        while time.time() < deadline and _ps_alive(pid):
            time.sleep(0.1)
        assert not _ps_alive(pid), f"worker still alive: {pid}"

        # WIP commit has the last written line
        log = subprocess.run(["git", "log", "--oneline", "-1"], cwd=wt, capture_output=True, text=True, check=True)
        assert "WIP" in log.stdout or "maintenance" in log.stdout.lower(), log.stdout
        show = subprocess.run(["git", "show", "--name-only", "--format="], cwd=wt, capture_output=True, text=True, check=True)
        assert "progress.txt" in show.stdout
        committed = subprocess.run(["git", "show", "HEAD:progress.txt"], cwd=wt, capture_output=True, text=True, check=True).stdout.splitlines()
        last_written = [line for line in (wt / "progress.txt").read_text().splitlines() if line.strip()][-1]
        assert last_written in committed

        # tries unchanged (1 attempt, not failed/cancelled)
        import sqlite3
        conn = sqlite3.connect(str(db))
        try:
            attempts = conn.execute("SELECT error_class, result_class FROM attempts WHERE job_id=?", (job_id,)).fetchall()
            states = conn.execute("SELECT state FROM jobs WHERE id=?", (job_id,)).fetchone()
        finally:
            conn.close()
        assert states[0] == "queued"
        assert all(a[0] != "failed" for a in attempts)
        assert len(attempts) == 1
    finally:
        _stop_service(proc)


def test_4_job_submitted_during_drain_is_accepted_and_runs_after_cancel(tmp_path: Path) -> None:
    worker = _make_worker_script(tmp_path)
    db = tmp_path / "curator.db"
    proc, port = _start_service(tmp_path, db=db, worker=worker, extra_env={"CURATOR_DRAIN_SECONDS": "120"})
    try:
        wt1, brief1 = _make_worktree(tmp_path, "wt1")
        job1 = _submit_job(port, wt1, brief1, "job1")
        _wait_job_state(port, job1, {"running"})
        _wait_for_lines(wt1 / "progress.txt", 2)

        drain = _request(port, "POST", "/api/maintenance/drain", {"minutes": 2, "reason": "test", "after_restart": "resume"})
        assert drain.get("active") is True

        wt2, brief2 = _make_worktree(tmp_path, "wt2")
        # job submitted during drain must be accepted (not 409)
        res = _request(port, "POST", "/api/jobs", {"worktree": str(wt2), "brief_path": str(brief2), "title": "job2", "kind": "backend_agentic", "privacy": "dev", "lane": 2})
        assert res.get("_status") is None, res
        assert "job_id" in res
        job2 = res["job_id"]
        # it waits (queued) while drain is active
        time.sleep(2)
        j2 = _job(port, job2)
        assert j2["state"] in ("queued", "requested")

        # cancel drain
        _request(port, "POST", "/api/maintenance/cancel", {})
        j2 = _wait_job_state(port, job2, {"running", "done"}, timeout=20)
        assert j2["state"] in ("running", "done")
    finally:
        _stop_service(proc)

def test_2_sigterm_saves_both_and_resumes_in_order_before_waiting(tmp_path: Path) -> None:
    # Worker records start order and then sleeps; on SIGTERM exits.
    worker = tmp_path / "worker.py"
    worker.write_text(
        "import time, signal, sys, os, pathlib\n"
        "signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))\n"
        "order = pathlib.Path(os.environ['ORDER_FILE'])\n"
        "with order.open('a') as f: f.write(os.environ.get('CURATOR_JOB_ID','')+'\\n'); f.flush()\n"
        "i=0\n"
        "while True:\n"
        "    i+=1\n"
        "    with open('progress.txt','a') as f: f.write(str(i)+'\\n'); f.flush()\n"
        "    time.sleep(0.2)\n"
    )
    db = tmp_path / "curator.db"
    order = tmp_path / "order.txt"
    proc, port = _start_service(tmp_path, db=db, worker=worker, extra_env={"ORDER_FILE": str(order), "CURATOR_DRAIN_SECONDS": "60"})
    try:
        wt1, brief1 = _make_worktree(tmp_path, "wt1")
        wt2, brief2 = _make_worktree(tmp_path, "wt2")
        # submit in order
        job1 = _submit_job(port, wt1, brief1, "job1")
        _wait_job_state(port, job1, {"running"})
        job2 = _submit_job(port, wt2, brief2, "job2")
        _wait_job_state(port, job2, {"running"})
        _wait_for_lines(wt1 / "progress.txt", 2)
        _wait_for_lines(wt2 / "progress.txt", 2)

        # plain SIGTERM (no drain)
        rc, out = _stop_service(proc)
        # After a clean stop uvicorn hands the signal on, so the process ends by SIGTERM.
        assert rc in (0, -signal.SIGTERM), f"exit {rc}\n{out[-2000:]}"
        assert "Traceback" not in out, out[-2000:]

        # both committed
        for wt in (wt1, wt2):
            log = subprocess.run(["git", "log", "--oneline", "-1"], cwd=wt, capture_output=True, text=True, check=True)
            assert "WIP" in log.stdout or "maintenance" in log.stdout.lower(), log.stdout

        # add a third job that was waiting (queued) in DB
        import sqlite3
        conn = sqlite3.connect(str(db))
        try:
            conn.execute("INSERT INTO jobs (id, worktree, brief_path, kind, lane, priority, privacy, requested_by, state, created_at, updated_at, min_context, needs_vision, small_fix, title, harness) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                ("job_wait", str(tmp_path/"wt3"), str(tmp_path/"briefs"/"wt3.md"), "backend_agentic",2,5,"dev","test","queued", "2026-01-01T00:00:00+00:00","2026-01-01T00:00:00+00:00",0,0,0,"wait","opencode"))
            conn.commit()
        finally:
            conn.close()
        (tmp_path/"wt3").mkdir(exist_ok=True)
        _init_git_repo(tmp_path/"wt3")
        (tmp_path/"briefs"/"wt3.md").write_text("# wait\n")

        # relaunch: worker exits immediately but records start order
        worker2 = tmp_path / "worker2.py"
        worker2.write_text(
            "import os, pathlib\n"
            "order = pathlib.Path(os.environ['ORDER_FILE'])\n"
            "with order.open('a') as f: f.write(os.environ.get('CURATOR_JOB_ID','')+'\\n'); f.flush()\n"
            "raise SystemExit(0)\n"
        )
        # One job at a time, so the file shows the order Curator chose, not which process wrote first.
        proc2, _port2 = _start_service(tmp_path, db=db, worker=worker2, extra_env={"ORDER_FILE": str(order), "CURATOR_MAX_ACTIVE_JOBS": "1"})
        try:
            # wait for jobs to be resumed and processed
            deadline = time.time() + 20
            while time.time() < deadline:
                lines = order.read_text().splitlines() if order.exists() else []
                if len(lines) >= 5:  # 2 from the first run and 3 from the relaunch
                    break
                time.sleep(0.2)
            lines = [line for line in order.read_text().splitlines() if line.strip()]
            # first two lines are original starts; resumed starts follow
            resumed = lines[2:]
            assert job1 in resumed, (job1, job2, resumed)
            assert job2 in resumed, (job1, job2, resumed)
            assert resumed.index(job1) < resumed.index(job2)
            # and both before waiting job
            assert resumed == [job1, job2, "job_wait"], resumed
        finally:
            _stop_service(proc2)
    finally:
        if proc.poll() is None:
            _stop_service(proc)


def test_3_kill_9_and_relaunch_resumes(tmp_path: Path) -> None:
    worker = _make_worker_script(tmp_path)
    db = tmp_path / "curator.db"
    proc, port = _start_service(tmp_path, db=db, worker=worker)
    try:
        wt, brief = _make_worktree(tmp_path, "wt1")
        job_id = _submit_job(port, wt, brief, "job1")
        _wait_job_state(port, job_id, {"running"})
        _wait_for_lines(wt / "progress.txt", 2)
        # kill -9
        os.kill(proc.pid, signal.SIGKILL)
        proc.wait(timeout=5)
    finally:
        if proc.poll() is None:
            proc.kill()
    # relaunch
    worker2 = tmp_path / "worker2.py"
    worker2.write_text("import time\nwith open('resumed.txt','w') as f: f.write('yes\\n')\ntime.sleep(1)\n")
    proc2, port2 = _start_service(tmp_path, db=db, worker=worker2)
    try:
        j = _wait_job_state(port2, job_id, {"running", "queued", "done"}, timeout=20)
        assert j["state"] in ("queued", "running", "done")
        # eventually worker runs (resumed.txt created)
        deadline = time.time() + 20
        while time.time() < deadline and not (wt / "resumed.txt").exists():
            time.sleep(0.2)
        assert (wt / "resumed.txt").exists()
    finally:
        _stop_service(proc2)


def test_5_stay_survives_restart_after_deadline_resume_does_not(tmp_path: Path) -> None:
    worker = _make_worker_script(tmp_path)
    db = tmp_path / "curator.db"
    # stay case
    proc, port = _start_service(tmp_path, db=db, worker=worker, extra_env={"CURATOR_DRAIN_SECONDS": "1"})
    try:
        wt, brief = _make_worktree(tmp_path, "wt1")
        job_id = _submit_job(port, wt, brief, "job1")
        _wait_job_state(port, job_id, {"running"})
        _wait_for_lines(wt / "progress.txt", 2)
        _request(port, "POST", "/api/maintenance/drain", {"minutes": 1, "reason": "test", "after_restart": "stay"})
        _wait_job_state(port, job_id, {"queued"}, timeout=20)
        # wait past deadline
        time.sleep(2)
        status = _request(port, "GET", "/api/maintenance")
        assert status.get("active") is True
        assert status.get("after_restart") == "stay"
        _stop_service(proc)
        # relaunch
        proc2, port2 = _start_service(tmp_path, db=db, worker=worker, extra_env={"CURATOR_DRAIN_SECONDS": "60"})
        try:
            status2 = _request(port2, "GET", "/api/maintenance")
            assert status2.get("active") is True
            assert status2.get("after_restart") == "stay"
        finally:
            _stop_service(proc2)
    finally:
        if proc.poll() is None:
            _stop_service(proc)

    # resume case
    db2 = tmp_path / "curator2.db"
    proc, port = _start_service(tmp_path, db=db2, worker=worker, extra_env={"CURATOR_DRAIN_SECONDS": "1"})
    try:
        wt2, brief2 = _make_worktree(tmp_path, "wt2")
        job2 = _submit_job(port, wt2, brief2, "job2")
        _wait_job_state(port, job2, {"running"})
        _wait_for_lines(wt2 / "progress.txt", 2)
        _request(port, "POST", "/api/maintenance/drain", {"minutes": 1, "reason": "test", "after_restart": "resume"})
        _wait_job_state(port, job2, {"queued"}, timeout=20)
        time.sleep(2)
        _stop_service(proc)
        proc2, port2 = _start_service(tmp_path, db=db2, worker=worker, extra_env={"CURATOR_DRAIN_SECONDS": "60"})
        try:
            status2 = _request(port2, "GET", "/api/maintenance")
            assert status2.get("active") is False
        finally:
            _stop_service(proc2)
    finally:
        if proc.poll() is None:
            _stop_service(proc)


def test_6_no_ai_review_or_probe_starts_during_drain(tmp_path: Path) -> None:
    worker = _make_worker_script(tmp_path)
    db = tmp_path / "curator.db"
    proc, port = _start_service(tmp_path, db=db, worker=worker, extra_env={"CURATOR_DRAIN_SECONDS": "120"})
    try:
        wt, brief = _make_worktree(tmp_path, "wt1")
        job_id = _submit_job(port, wt, brief, "job1")
        _wait_job_state(port, job_id, {"running"})
        _request(port, "POST", "/api/maintenance/drain", {"minutes": 2, "reason": "test", "after_restart": "stay"})
        # attempt to trigger probe/sweep endpoints if present; at minimum confirm drain blocks by status
        status = _request(port, "GET", "/api/maintenance")
        assert status.get("active") is True
        # no new reviews should start (AI_REVIEW_STARTED events absent)
        import sqlite3
        conn = sqlite3.connect(str(db))
        try:
            n = conn.execute("SELECT COUNT(*) FROM job_events WHERE type='AI_REVIEW_STARTED'").fetchone()[0]
        finally:
            conn.close()
        assert n == 0
    finally:
        _stop_service(proc)


def test_7_status_under_200ms_with_500_finished_jobs(tmp_path: Path) -> None:
    worker = _make_worker_script(tmp_path)
    db = tmp_path / "curator.db"
    proc, port = _start_service(tmp_path, db=db, worker=worker)
    try:
        # insert 500 finished jobs
        import sqlite3
        conn = sqlite3.connect(str(db))
        try:
            for i in range(500):
                conn.execute(
                    "INSERT INTO jobs (id, worktree, brief_path, kind, lane, priority, privacy, requested_by, state, created_at, updated_at, min_context, needs_vision, small_fix, title, harness)"
                    " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (f"job_done_{i}", f"/tmp/nope{i}", f"/tmp/nope{i}.md", "backend_agentic",2,5,"dev","test","done","2026-01-01T00:00:00+00:00","2026-01-01T00:00:00+00:00",0,0,0,f"done{i}","opencode"),
                )
            conn.commit()
        finally:
            conn.close()
        # warm
        _request(port, "GET", "/api/maintenance")
        times = []
        for _ in range(5):
            t0 = time.perf_counter()
            res = _request(port, "GET", "/api/maintenance")
            times.append(time.perf_counter() - t0)
            assert "_status" not in res
        assert min(times) < 0.2, times
    finally:
        _stop_service(proc)


def test_8_a_cancelled_drain_lets_the_stopped_job_go_on(tmp_path: Path) -> None:
    db = tmp_path / "curator.db"
    proc, port = _start_service(tmp_path, db=db, worker=_make_worker_script(tmp_path), extra_env={"CURATOR_DRAIN_SECONDS": "1"})
    try:
        wt, brief = _make_worktree(tmp_path, "wt1")
        job_id = _submit_job(port, wt, brief, "job1")
        _wait_for_lines(wt / "progress.txt", 2)
        _request(port, "POST", "/api/maintenance/drain", {"minutes": 1, "reason": "test", "after_restart": "stay"})
        _wait_job_state(port, job_id, {"queued"})
        written = len((wt / "progress.txt").read_text().splitlines())
        time.sleep(2)
        assert _job(port, job_id)["state"] == "queued"  # still waiting: the drain is on
        _request(port, "POST", "/api/maintenance/cancel", {})
        _wait_job_state(port, job_id, {"running"})
        _wait_for_lines(wt / "progress.txt", written + 3)
    finally:
        _stop_service(proc)


def test_9_a_job_that_finished_during_the_drain_is_not_run_again(tmp_path: Path) -> None:
    worker = tmp_path / "worker.py"
    worker.write_text("import time\nopen('runs.txt', 'a').write('run\\n')\ntime.sleep(3)\n")
    db = tmp_path / "curator.db"
    proc, port = _start_service(tmp_path, db=db, worker=worker, extra_env={"CURATOR_DRAIN_SECONDS": "60"})
    wt, brief = _make_worktree(tmp_path, "wt1")
    try:
        job_id = _submit_job(port, wt, brief, "job1")
        _wait_for_lines(wt / "runs.txt", 1)
        _request(port, "POST", "/api/maintenance/drain", {"minutes": 1, "reason": "test", "after_restart": "resume"})
        _wait_job_state(port, job_id, {"done"})
    finally:
        _stop_service(proc)
    proc, port = _start_service(tmp_path, db=db, worker=worker)
    try:
        time.sleep(3)
        assert _job(port, job_id)["state"] == "done"
        assert (wt / "runs.txt").read_text() == "run\n"
    finally:
        _stop_service(proc)


def test_10_one_unreadable_job_does_not_keep_the_service_down(tmp_path: Path) -> None:
    import sqlite3

    worker = tmp_path / "worker.py"
    worker.write_text("raise SystemExit(0)\n")
    db = tmp_path / "curator.db"
    proc, _port = _start_service(tmp_path, db=db, worker=worker)
    _stop_service(proc)
    wt, brief = _make_worktree(tmp_path, "wt1")
    with sqlite3.connect(str(db)) as conn:
        for job_id, lane in (("job_bad", "not-a-lane"), ("job_good", 2)):
            conn.execute(
                "INSERT INTO jobs (id, worktree, brief_path, kind, lane, priority, privacy, requested_by, state,"
                " created_at, updated_at, needs_vision, small_fix, harness) VALUES (?,?,?,?,?,5,'dev','test','queued',"
                "'2026-01-01T00:00:00+00:00','2026-01-01T00:00:00+00:00',0,0,'opencode')",
                (job_id, str(wt), str(brief), "backend_agentic", lane),
            )
    proc, port = _start_service(tmp_path, db=db, worker=worker)
    try:
        _wait_job_state(port, "job_bad", {"failed"})
        _wait_job_state(port, "job_good", {"done"})
    finally:
        _stop_service(proc)
