"""File-based job queue and status for the out-of-process benchmark runner.

The web process only enqueues jobs and tails the event log.  The
``benchmark-runner`` container owns the actual run, so restarting or
recreating ``alpaca-web`` no longer kills an in-flight benchmark.

Everything lives under ``data/benchmark_runs`` (shared by both containers):

    queue/<run_id>.json       pending job
    running/<run_id>.json     claimed job
    done/<run_id>.json        completed/cancelled job
    failed/<run_id>.json      failed job
    events/<run_id>.jsonl     append-only progress events
    history/<run_id>.json     final job record
    cancel/<run_id>           cooperative cancellation marker
    kill/<run_id>             force-kill marker (worker exits immediately)
    active.json               compact status for /api/status and restart recovery

The store is deliberately dependency-free: no Redis, no Docker socket, no
network RPC.  A single worker owns the queue; the web app is a reader/writer.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

DEFAULT_RUNS_DIR = Path(os.getenv("BENCHMARK_RUNS_DIR", "data/benchmark_runs"))

#: Statuses that mean "a job is queued or executing".
ACTIVE_STATUSES = frozenset({"queued", "running"})

#: Statuses that are safe to move into ``done`` rather than ``failed``.
SUCCESS_STATUSES = frozenset({"completed", "cancelled", "thermal_abort"})


def utc_now() -> str:
    """Local timestamp, matching the rest of the benchmark result files."""
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _atomic_write_json(path: Path, payload: Any) -> None:
    """Write JSON via a temporary file so readers never see a half file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=str)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _read_json(path: Path, default: Any = None) -> Any:
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return default


def _pid_alive(pid: Any) -> bool:
    try:
        value = int(pid)
    except (TypeError, ValueError):
        return False
    if value <= 0:
        return False
    try:
        os.kill(value, 0)
    except OSError:
        return False
    return True


def compact_test_result(data: dict[str, Any]) -> dict[str, Any]:
    """Trim a ``test_complete`` event to the fields the live UI needs."""
    result = data.get("result") or {}
    if not isinstance(result, dict):
        result = {}
    error = result.get("error") or result.get("code_error") or ""
    return {
        "model": data.get("model"),
        "test_id": data.get("test_id"),
        "test_label": data.get("test_label"),
        "category": data.get("category"),
        "success": result.get("success"),
        "score": result.get("score"),
        "functional_pass": result.get("functional_pass"),
        "code_ran": result.get("code_ran"),
        "lint_passed": result.get("lint_passed"),
        "failure_kind": result.get("failure_kind"),
        "error": str(error)[:500],
        "latency": result.get("latency"),
        "tokens_generated": result.get("tokens_generated"),
        "requested_num_predict": result.get("requested_num_predict"),
        "num_predict": result.get("num_predict"),
        "finish_reason": result.get("finish_reason"),
        "retry_count": result.get("retry_count"),
        "continuation_count": result.get("continuation_count"),
        "repair_tokens_generated": result.get("repair_tokens_generated"),
        "repair_latency": result.get("repair_latency"),
        "repair_wall_latency": result.get("repair_wall_latency"),
        "repaired": result.get("repaired"),
        "repair_failed_note": result.get("repair_failed_note"),
    }


def compact_model_summary(data: dict[str, Any]) -> dict[str, Any]:
    """Trim a ``model_complete`` event for the durable status file.

    The full model record stays in the event log and in the benchmark's own
    per-model result file; the status file only needs enough to draw a summary
    after a web-process restart.
    """
    record = data.get("results") or {}
    tasks: list[Any] = []
    if isinstance(record, dict):
        tasks = record.get("tasks") or record.get("tests") or []
    elif isinstance(record, list):
        tasks = record
    passed = sum(1 for task in tasks if isinstance(task, dict) and task.get("success"))
    return {
        "model": data.get("model"),
        "task_count": len(tasks),
        "success_count": passed,
    }


def apply_event(status: dict[str, Any], event: str, data: dict[str, Any]) -> dict[str, Any]:
    """Return an updated compact active-run status for one progress event.

    This mirrors the web app's in-process progress callback closely enough for
    ``/api/status`` and a web restart.  Full result payloads are intentionally
    not copied into the status file.
    """
    status = dict(status or {})
    data = data or {}

    if event == "benchmark_start":
        status.update(
            {
                "status": "running",
                "type": data.get("type") or status.get("type"),
                "models": data.get("models") or [],
                "use_proxy": data.get("use_proxy", True),
                "tests_completed": 0,
                "total_tests": data.get("total_tests") or 0,
                "current_model": None,
                "current_test": None,
                "current_category": None,
                "results": [],
                "test_results": [],
                "start_time": data.get("timestamp") or utc_now(),
                "saved_as": None,
                "error": None,
            }
        )
    elif event == "model_start":
        status["current_model"] = data.get("model")
        status["current_test"] = None
        status["current_category"] = None
    elif event == "test_start":
        status["current_model"] = data.get("model") or status.get("current_model")
        status["current_test"] = data.get("test_label")
        status["current_category"] = data.get("category")
    elif event == "test_step":
        status["current_model"] = data.get("model") or status.get("current_model")
        status["current_test"] = (
            f"{data.get('workflow_label') or data.get('workflow')} - turn "
            f"{data.get('step')}/{data.get('total')}: {data.get('label')}"
        )
        status["current_category"] = data.get("category")
    elif event == "test_complete":
        try:
            status["tests_completed"] = int(status.get("tests_completed") or 0) + 1
        except (TypeError, ValueError):
            status["tests_completed"] = 1
        status.setdefault("test_results", []).append(compact_test_result(data))
    elif event == "model_complete":
        status.setdefault("results", []).append(compact_model_summary(data))
    elif event == "benchmark_complete":
        status.update(
            {
                "status": data.get("status") or "completed",
                "saved_as": data.get("saved_as"),
                "current_model": None,
                "current_test": None,
                "current_category": None,
            }
        )
    elif event == "benchmark_cancelled":
        status.update(
            {
                "status": "cancelled",
                "current_model": None,
                "current_test": None,
                "current_category": None,
            }
        )
    elif event == "benchmark_error":
        status.update(
            {
                "status": "failed",
                "error": str(data.get("error") or data)[:1000],
                "current_model": None,
                "current_test": None,
                "current_category": None,
            }
        )
    return status


class BenchmarkRunStore:
    """Read/write the shared run directory.  Safe for one worker + web readers."""

    def __init__(self, root: Path | str | None = None) -> None:
        self.root = Path(root) if root is not None else DEFAULT_RUNS_DIR
        self.queue_dir = self.root / "queue"
        self.running_dir = self.root / "running"
        self.done_dir = self.root / "done"
        self.failed_dir = self.root / "failed"
        self.events_dir = self.root / "events"
        self.history_dir = self.root / "history"
        self.cancel_dir = self.root / "cancel"
        self.kill_dir = self.root / "kill"
        self.active_file = self.root / "active.json"
        self.ensure()

    def ensure(self) -> None:
        for directory in (
            self.root,
            self.queue_dir,
            self.running_dir,
            self.done_dir,
            self.failed_dir,
            self.events_dir,
            self.history_dir,
            self.cancel_dir,
            self.kill_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def new_run_id(self, prefix: str = "run") -> str:
        safe = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in (prefix or "run"))
        return f"{safe}_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"

    def enqueue(self, job_type: str, payload: dict[str, Any], run_id: str | None = None) -> dict[str, Any]:
        run_id = run_id or self.new_run_id(job_type)
        job = {
            "run_id": run_id,
            "type": job_type,
            "created_at": utc_now(),
            "payload": payload or {},
        }
        _atomic_write_json(self.queue_dir / f"{run_id}.json", job)
        return job

    def pending_jobs(self) -> list[Path]:
        return sorted(self.queue_dir.glob("*.json"))

    def running_jobs(self) -> list[Path]:
        return sorted(self.running_dir.glob("*.json"))

    def read_active(self) -> dict[str, Any] | None:
        return _read_json(self.active_file)

    def write_active(self, status: dict[str, Any]) -> dict[str, Any]:
        status = dict(status or {})
        status["updated_at"] = utc_now()
        _atomic_write_json(self.active_file, status)
        return status

    def update_active(self, **fields: Any) -> dict[str, Any]:
        active = self.read_active() or {}
        active.update(fields)
        return self.write_active(active)

    def has_pending_or_running(self) -> bool:
        if self.pending_jobs() or self.running_jobs():
            return True
        active = self.read_active() or {}
        if active.get("status") in ACTIVE_STATUSES:
            # A "running" status with a dead pid is stale; let the worker recover
            # it rather than blocking the UI forever.
            if active.get("status") == "running" and not _pid_alive(active.get("pid")):
                return False
            return True
        return False

    def claim_next(self) -> tuple[dict[str, Any], Path] | None:
        for path in self.pending_jobs():
            try:
                job = _read_json(path)
                if not isinstance(job, dict):
                    continue
                run_id = job.get("run_id") or path.stem
                if self.kill_requested(run_id):
                    self._move(path, self.failed_dir, job, status="killed")
                    try:
                        (self.kill_dir / run_id).unlink()
                    except FileNotFoundError:
                        pass
                    continue
                if self.cancel_requested(run_id):
                    self._move(path, self.done_dir, job, status="cancelled")
                    continue
                target = self.running_dir / path.name
                os.replace(path, target)
                job["claimed_at"] = utc_now()
                job["pid"] = os.getpid()
                _atomic_write_json(target, job)
                return job, target
            except FileNotFoundError:
                # Another worker claimed it (only one is expected, but harmless).
                continue
        return None

    def finish(
        self,
        job_path: Path,
        status: str,
        saved_as: str | None = None,
        error: str | None = None,
    ) -> dict[str, Any]:
        job = _read_json(job_path, {}) or {}
        run_id = job.get("run_id") or job_path.stem
        active = self.read_active() or {}
        if active.get("run_id") == run_id:
            active.update(
                {
                    "status": status,
                    "saved_as": saved_as,
                    "error": error,
                    "current_model": None,
                    "current_test": None,
                    "current_category": None,
                }
            )
            self.write_active(active)
        history = {
            **job,
            "status": status,
            "saved_as": saved_as,
            "error": error,
            "finished_at": utc_now(),
        }
        _atomic_write_json(self.history_dir / f"{run_id}.json", history)
        target_dir = self.done_dir if status in SUCCESS_STATUSES else self.failed_dir
        self._move(
            job_path,
            target_dir,
            job,
            status=status,
            extra={"saved_as": saved_as, "error": error, "finished_at": utc_now()},
        )
        for marker in (self.cancel_dir / run_id, self.kill_dir / run_id):
            try:
                marker.unlink()
            except FileNotFoundError:
                pass
        return history

    def _move(
        self,
        path: Path,
        target_dir: Path,
        job: dict[str, Any],
        status: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        target_dir.mkdir(parents=True, exist_ok=True)
        if status:
            job["status"] = status
        if extra:
            job.update(extra)
        _atomic_write_json(target_dir / path.name, job)
        try:
            path.unlink()
        except FileNotFoundError:
            pass

    def append_event(self, run_id: str, event: str, data: dict[str, Any]) -> dict[str, Any]:
        self.events_dir.mkdir(parents=True, exist_ok=True)
        path = self.events_dir / f"{run_id}.jsonl"
        record = {"ts": utc_now(), "event": event, "data": data or {}}
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, default=str) + "\n")
            handle.flush()
        return record

    def read_events(self, run_id: str, offset: int = 0) -> tuple[list[dict[str, Any]], int]:
        """Read complete event lines from ``offset``; leave partial writes for later."""
        path = self.events_dir / f"{run_id}.jsonl"
        if not path.exists():
            return [], offset
        try:
            with open(path, "rb") as handle:
                handle.seek(max(0, int(offset)))
                chunk = handle.read()
        except OSError:
            return [], offset
        end = chunk.rfind(b"\n")
        if end == -1:
            return [], offset
        complete = chunk[: end + 1]
        new_offset = max(0, int(offset)) + len(complete)
        records: list[dict[str, Any]] = []
        for line in complete.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if isinstance(record, dict):
                records.append(record)
        return records, new_offset

    def request_cancel(self, run_id: str) -> None:
        self.cancel_dir.mkdir(parents=True, exist_ok=True)
        (self.cancel_dir / run_id).write_text(utc_now(), encoding="utf-8")

    def cancel_requested(self, run_id: str) -> bool:
        return (self.cancel_dir / run_id).exists()

    def request_kill(self, run_id: str) -> None:
        """Ask the worker to terminate the job immediately.

        The web route also kills the worker container; this marker is the
        fallback that lets the worker exit itself if Docker is unavailable or
        the container kill races with the end of the job.
        """
        self.kill_dir.mkdir(parents=True, exist_ok=True)
        (self.kill_dir / run_id).write_text(utc_now(), encoding="utf-8")

    def kill_requested(self, run_id: str) -> bool:
        return (self.kill_dir / run_id).exists()

    def finalize_killed(self, run_id: str, error: str = "Killed by user") -> bool:
        """Finalize a force-killed job after the worker has been stopped.

        Handles both a claimed job (``running``) and a job still waiting in the
        queue.  Returns ``True`` when a job file was moved to ``failed``.
        """
        finished = False
        for path in self.running_jobs():
            job = _read_json(path) or {}
            if (job.get("run_id") or path.stem) == run_id:
                self.finish(path, "killed", error=error)
                finished = True
                break
        if not finished:
            for path in self.pending_jobs():
                job = _read_json(path) or {}
                if (job.get("run_id") or path.stem) == run_id:
                    self._move(path, self.failed_dir, job, status="killed")
                    for marker in (self.cancel_dir / run_id, self.kill_dir / run_id):
                        try:
                            marker.unlink()
                        except FileNotFoundError:
                            pass
                    finished = True
                    break
        active = self.read_active() or {}
        if active.get("run_id") == run_id and active.get("status") in ACTIVE_STATUSES:
            active.update(
                {
                    "status": "killed",
                    "error": error,
                    "current_model": None,
                    "current_test": None,
                    "current_category": None,
                }
            )
            self.write_active(active)
        return finished

    def cancel_pending(self) -> list[str]:
        cancelled: list[str] = []
        for path in self.pending_jobs():
            job = _read_json(path) or {}
            run_id = job.get("run_id") or path.stem
            self.request_cancel(run_id)
            cancelled.append(run_id)
        return cancelled

    def recover_stale(self) -> None:
        """Mark a previous worker's in-flight job as interrupted on startup.

        The worker is single-instance.  If it is starting, any ``running`` job
        belongs to a process that is gone.  Per-model result files written
        before the crash remain on disk.
        """
        active = self.read_active() or {}
        if active.get("status") == "running" and not _pid_alive(active.get("pid")):
            active.update(
                {
                    "status": "failed",
                    "error": "benchmark runner exited before the run completed",
                    "current_model": None,
                    "current_test": None,
                    "current_category": None,
                }
            )
            self.write_active(active)
        for path in self.running_jobs():
            job = _read_json(path, {}) or {}
            self._move(
                path,
                self.failed_dir,
                job,
                status="failed",
                extra={"error": "benchmark runner restarted", "finished_at": utc_now()},
            )

    def hydrate_active_run(self, active_run: dict[str, Any]) -> dict[str, Any]:
        """Copy durable status fields into the web app's in-memory ``active_run``.

        Full result corpora are intentionally not restored; the dashboard loads
        those from the benchmark result files.  The compact ``test_results``
        list is kept so live failure counts survive a web restart.
        """
        ext = self.read_active()
        if not ext:
            return active_run
        if active_run.get("run_id") == ext.get("run_id") and active_run.get("status") == "running":
            return active_run
        for key in (
            "run_id",
            "status",
            "type",
            "current_model",
            "current_test",
            "current_category",
            "tests_completed",
            "total_tests",
            "models",
            "use_proxy",
            "start_time",
            "saved_as",
            "error",
        ):
            if key in ext:
                active_run[key] = ext[key]
        active_run["results"] = []
        active_run["test_results"] = list(ext.get("test_results") or [])
        return active_run
