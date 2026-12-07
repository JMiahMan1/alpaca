"""Tests for the out-of-process benchmark queue and web enqueue path."""

from __future__ import annotations

import json

import pytest

from web.benchmark_jobs import BenchmarkRunStore, apply_event


@pytest.fixture
def store(tmp_path):
    return BenchmarkRunStore(tmp_path / "benchmark_runs")


@pytest.fixture
def client(monkeypatch):
    import web.app as web_app

    web_app.app.config["TESTING"] = True
    with web_app.app.test_client() as client:
        with web_app.active_run_lock:
            web_app.active_run.update(
                {
                    "status": "idle",
                    "type": None,
                    "run_id": None,
                    "current_model": None,
                    "current_test": None,
                    "current_category": None,
                    "tests_completed": 0,
                    "total_tests": 0,
                    "models": [],
                    "use_proxy": True,
                    "results": [],
                    "test_results": [],
                    "start_time": None,
                    "saved_as": None,
                    "error": None,
                }
            )
        yield client


@pytest.fixture
def external_client(client, store, monkeypatch):
    import web.app as web_app

    monkeypatch.setattr(web_app, "benchmark_runs", store)
    monkeypatch.setenv("BENCHMARK_RUNNER_MODE", "external")
    return client


def test_enqueue_claim_finish_and_active_status(store):
    job = store.enqueue("shared_llm", {"models": ["m"], "use_proxy": True})
    assert len(store.pending_jobs()) == 1

    claimed = store.claim_next()
    assert claimed is not None
    claimed_job, job_path = claimed
    assert claimed_job["run_id"] == job["run_id"]
    assert not store.pending_jobs()
    assert len(store.running_jobs()) == 1

    store.write_active({"run_id": job["run_id"], "status": "running", "pid": 0})
    store.append_event(job["run_id"], "benchmark_start", {"models": ["m"], "total_tests": 1})
    store.append_event(
        job["run_id"],
        "test_complete",
        {"model": "m", "test_id": "t1", "test_label": "T1", "category": "c", "result": {"success": True}},
    )
    events, offset = store.read_events(job["run_id"], 0)
    assert [event["event"] for event in events] == ["benchmark_start", "test_complete"]
    assert offset > 0

    history = store.finish(job_path, "completed", saved_as="data/result.json")
    assert history["status"] == "completed"
    assert not store.running_jobs()
    assert len(list(store.done_dir.glob("*.json"))) == 1
    assert (store.history_dir / f"{job['run_id']}.json").exists()
    active = store.read_active()
    assert active["status"] == "completed"
    assert active["saved_as"] == "data/result.json"


def test_cancel_marker_skips_a_queued_job(store):
    job = store.enqueue("shared_llm", {"models": ["m"]})
    store.request_cancel(job["run_id"])
    assert store.claim_next() is None
    assert not store.pending_jobs()
    done = list(store.done_dir.glob("*.json"))
    assert len(done) == 1
    assert json.loads(done[0].read_text())["status"] == "cancelled"


def test_read_events_waits_for_a_complete_line(store):
    job = store.enqueue("shared_llm", {"models": ["m"]})
    path = store.events_dir / f"{job['run_id']}.jsonl"
    path.write_text('{"event":"benchmark_start","data":{}}', encoding="utf-8")

    events, offset = store.read_events(job["run_id"], 0)
    assert events == []
    assert offset == 0

    with path.open("a", encoding="utf-8") as handle:
        handle.write("\n")
    events, offset = store.read_events(job["run_id"], 0)
    assert len(events) == 1
    assert events[0]["event"] == "benchmark_start"
    assert offset == path.stat().st_size


def test_apply_event_tracks_progress_and_compacts_results():
    status = {}
    status = apply_event(
        status,
        "benchmark_start",
        {"models": ["m"], "use_proxy": True, "total_tests": 2, "timestamp": "t0"},
    )
    assert status["status"] == "running"
    assert status["tests_completed"] == 0
    assert status["total_tests"] == 2

    status = apply_event(
        status,
        "test_complete",
        {
            "model": "m",
            "test_id": "t1",
            "test_label": "T1",
            "category": "c",
            "result": {"success": True, "latency": 1.5},
        },
    )
    assert status["tests_completed"] == 1
    assert status["test_results"][0]["test_id"] == "t1"
    assert status["test_results"][0]["latency"] == 1.5

    status = apply_event(
        status,
        "model_complete",
        {"model": "m", "results": {"tasks": [{"success": True}, {"success": False}]}},
    )
    assert status["results"] == [{"model": "m", "task_count": 2, "success_count": 1}]

    status = apply_event(
        status,
        "benchmark_complete",
        {"status": "completed", "saved_as": "data/result.json"},
    )
    assert status["status"] == "completed"
    assert status["saved_as"] == "data/result.json"
    assert status["current_model"] is None


def test_apply_event_records_runner_errors():
    status = apply_event({}, "benchmark_error", {"error": "boom"})
    assert status["status"] == "failed"
    assert status["error"] == "boom"


def test_recover_stale_marks_previous_running_job_failed(store):
    job = store.enqueue("shared_llm", {"models": ["m"]})
    claimed = store.claim_next()
    assert claimed is not None
    store.write_active({"run_id": job["run_id"], "status": "running", "pid": 0})

    store.recover_stale()

    active = store.read_active()
    assert active["status"] == "failed"
    assert not store.running_jobs()
    assert len(list(store.failed_dir.glob("*.json"))) == 1


def test_hydrate_active_run_copies_scalars_not_the_result_corpus(store):
    store.write_active(
        {
            "run_id": "r1",
            "status": "running",
            "type": "shared_llm",
            "models": ["m"],
            "tests_completed": 3,
            "total_tests": 10,
            "test_results": [{"test_id": "t1"}],
            "results": [{"model": "m", "big": "payload"}],
        }
    )
    active_run = {"status": "idle", "run_id": None, "results": [], "test_results": []}
    store.hydrate_active_run(active_run)
    assert active_run["run_id"] == "r1"
    assert active_run["status"] == "running"
    assert active_run["tests_completed"] == 3
    assert active_run["results"] == []
    assert active_run["test_results"] == [{"test_id": "t1"}]


def test_has_pending_or_running_follows_the_job_lifecycle(store):
    job = store.enqueue("shared_llm", {"models": ["m"]})
    assert store.has_pending_or_running() is True
    claimed = store.claim_next()
    assert claimed is not None
    assert store.has_pending_or_running() is True
    store.write_active({"run_id": job["run_id"], "status": "running", "pid": 0})
    store.finish(claimed[1], "completed", saved_as="data/result.json")
    assert store.has_pending_or_running() is False


@pytest.mark.parametrize(
    "endpoint,job_type",
    [
        ("/api/run/shared_llm", "shared_llm"),
        ("/api/run/multistep", "multistep"),
        ("/api/run", "general"),
    ],
)
def test_run_routes_enqueue_for_the_external_runner(external_client, store, endpoint, job_type):
    response = external_client.post(endpoint, json={"models": ["m"], "use_proxy": True})
    assert response.status_code == 200, response.get_data(as_text=True)
    payload = response.get_json()
    assert payload["run_id"]

    jobs = store.pending_jobs()
    assert len(jobs) == 1
    job = json.loads(jobs[0].read_text())
    assert job["type"] == job_type
    assert job["payload"]["models"] == ["m"]


def test_job_runner_executes_shared_llm_and_finalizes(store, monkeypatch):
    import web.benchmark_runner as runner

    monkeypatch.setattr(runner, "STORE", store)
    monkeypatch.setattr(runner, "_signal_proxy", lambda *args, **kwargs: None)

    async def fake_run(**kwargs):
        callback = kwargs["progress_callback"]
        callback("benchmark_start", {"models": ["m"], "use_proxy": True, "total_tests": 1, "timestamp": "t"})
        callback("model_start", {"model": "m"})
        callback(
            "test_complete",
            {
                "model": "m",
                "test_id": "t1",
                "test_label": "T1",
                "category": "c",
                "result": {"success": True},
            },
        )
        callback("model_complete", {"model": "m", "results": {"tasks": [{"success": True}]}})
        callback(
            "benchmark_complete",
            {
                "status": "completed",
                "saved_as": "data/result.json",
                "benchmark_version": "SharedLLM-v3",
                "results": [],
            },
        )
        return {"status": "completed", "saved_as": "data/result.json"}

    monkeypatch.setattr(runner.SHARED_BENCHMARK, "run_shared_llm_benchmarks", fake_run)
    job = store.enqueue("shared_llm", {"models": ["m"], "use_proxy": True})
    claimed = store.claim_next()
    assert claimed is not None
    runner.JobRunner(claimed[0], claimed[1]).run()

    active = store.read_active()
    assert active["status"] == "completed"
    assert active["tests_completed"] == 1
    assert active["saved_as"] == "data/result.json"
    events, _ = store.read_events(job["run_id"], 0)
    assert [event["event"] for event in events] == [
        "benchmark_start",
        "model_start",
        "test_complete",
        "model_complete",
        "benchmark_complete",
    ]
    assert not store.running_jobs()
    assert len(list(store.done_dir.glob("*.json"))) == 1


def test_shared_llm_external_run_blocks_a_second_job_and_cancels(external_client, store):
    response = external_client.post(
        "/api/run/shared_llm",
        json={"models": ["m"], "use_proxy": True, "test_ids": ["t1"]},
    )
    assert response.status_code == 200
    run_id = response.get_json()["run_id"]

    again = external_client.post("/api/run/shared_llm", json={"models": ["m2"]})
    assert again.status_code == 409

    cancelled = external_client.post("/api/cancel")
    assert cancelled.status_code == 200
    assert store.cancel_requested(run_id)


def test_store_force_kill_finalizes_a_running_job(store):
    job = store.enqueue("shared_llm", {"models": ["m"]})
    claimed = store.claim_next()
    assert claimed is not None
    store.write_active({"run_id": job["run_id"], "status": "running", "pid": 0})

    store.request_kill(job["run_id"])
    assert store.kill_requested(job["run_id"]) is True
    assert store.finalize_killed(job["run_id"], "Killed by user") is True

    active = store.read_active()
    assert active["status"] == "killed"
    assert active["error"] == "Killed by user"
    assert not store.running_jobs()
    assert len(list(store.failed_dir.glob("*.json"))) == 1
    assert store.kill_requested(job["run_id"]) is False


def test_job_runner_force_exit_finalizes_and_stops_the_process(store, monkeypatch):
    import web.benchmark_runner as runner

    monkeypatch.setattr(runner, "STORE", store)
    monkeypatch.setattr(runner, "_signal_proxy", lambda *args, **kwargs: None)
    job = store.enqueue("shared_llm", {"models": ["m"]})
    claimed = store.claim_next()
    assert claimed is not None
    job_runner = runner.JobRunner(claimed[0], claimed[1])

    class WorkerExit(Exception):
        pass

    def fake_exit(code):
        raise WorkerExit(code)

    monkeypatch.setattr(runner.os, "_exit", fake_exit)
    with pytest.raises(WorkerExit):
        job_runner._force_exit()
    job_runner._stop_heartbeat.set()

    active = store.read_active()
    assert active["status"] == "killed"
    assert active["error"] == "Killed by user"
    assert not store.running_jobs()
    assert len(list(store.failed_dir.glob("*.json"))) == 1


def test_kill_endpoint_force_finalizes_a_running_external_job(external_client, store, monkeypatch):
    import web.app as web_app

    monkeypatch.setattr(web_app, "_kill_benchmark_runner_container", lambda: True)
    response = external_client.post(
        "/api/run/shared_llm",
        json={"models": ["m"], "use_proxy": True, "test_ids": ["t1"]},
    )
    assert response.status_code == 200
    run_id = response.get_json()["run_id"]

    claimed = store.claim_next()
    assert claimed is not None
    store.write_active(
        {
            "run_id": run_id,
            "status": "running",
            "type": "shared_llm",
            "models": ["m"],
            "pid": 0,
        }
    )

    killed = external_client.post("/api/benchmark/kill")
    assert killed.status_code == 200, killed.get_data(as_text=True)
    payload = killed.get_json()
    assert payload["status"] == "killed"
    assert payload["container_killed"] is True
    assert not store.running_jobs()
    assert store.read_active()["status"] == "killed"
    assert store.kill_requested(run_id) is False


def test_kill_endpoint_rearms_the_marker_when_docker_kill_fails(external_client, store, monkeypatch):
    import web.app as web_app

    monkeypatch.setattr(web_app, "_kill_benchmark_runner_container", lambda: False)
    response = external_client.post(
        "/api/run/shared_llm",
        json={"models": ["m"], "use_proxy": True, "test_ids": ["t1"]},
    )
    assert response.status_code == 200
    run_id = response.get_json()["run_id"]
    claimed = store.claim_next()
    assert claimed is not None
    store.write_active({"run_id": run_id, "status": "running", "pid": 0})

    killed = external_client.post("/api/benchmark/kill")
    assert killed.status_code == 200
    assert killed.get_json()["container_killed"] is False
    assert store.kill_requested(run_id) is True
    assert store.read_active()["status"] == "killed"
    assert not store.running_jobs()


def test_kill_endpoint_cancels_a_queued_job_without_killing_the_worker(external_client, store, monkeypatch):
    import web.app as web_app

    calls = []
    monkeypatch.setattr(
        web_app,
        "_kill_benchmark_runner_container",
        lambda: calls.append("killed") or True,
    )
    response = external_client.post("/api/run/shared_llm", json={"models": ["m"]})
    assert response.status_code == 200
    run_id = response.get_json()["run_id"]

    killed = external_client.post("/api/benchmark/kill")
    assert killed.status_code == 200
    assert killed.get_json()["container_killed"] is False
    assert calls == []
    assert store.kill_requested(run_id) is False
    assert store.claim_next() is None
    assert len(list(store.failed_dir.glob("*.json"))) == 1


def test_kill_endpoint_rejects_when_no_run_is_active(external_client):
    response = external_client.post("/api/benchmark/kill")
    assert response.status_code == 400
    assert "No active benchmark" in response.get_json()["error"]


def test_kill_endpoint_kills_an_inprocess_run(client, monkeypatch):
    import threading as threading_mod

    import web.app as web_app

    monkeypatch.setenv("BENCHMARK_RUNNER_MODE", "thread")
    with web_app.active_run_lock:
        web_app.active_run["status"] = "running"
    cancel = threading_mod.Event()
    monkeypatch.setattr(web_app, "cancel_event", cancel)

    killed = client.post("/api/benchmark/kill")
    assert killed.status_code == 200, killed.get_data(as_text=True)
    payload = killed.get_json()
    assert payload["status"] == "killed"
    assert payload["container_killed"] is False
    assert web_app.active_run["status"] == "killed"
    assert web_app.active_run["error"] == "Killed by user"
    assert cancel.is_set()


def test_kill_endpoint_in_thread_mode_without_a_run(client, monkeypatch):
    monkeypatch.setenv("BENCHMARK_RUNNER_MODE", "thread")
    response = client.post("/api/benchmark/kill")
    assert response.status_code == 400
    assert "No active benchmark" in response.get_json()["error"]
