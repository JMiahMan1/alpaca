#!/usr/bin/env python3
"""Out-of-process benchmark runner.

Run this in the ``benchmark-runner`` container.  It polls the shared
``data/benchmark_runs/queue`` directory, executes one job at a time, writes
progress events and a compact status file, and saves results through the normal
benchmark modules.

The web process never executes a benchmark in this mode.  It enqueues a job and
tails ``events/<run_id>.jsonl`` to keep the dashboard live.  Restarting the web
container therefore cannot interrupt a run.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any

import httpx

# Match web/app.py's import layout: run as a script from /app, but make both
# /app and /app/web importable.
ROOT = Path(__file__).resolve().parent.parent
for path in (str(ROOT), str(ROOT / "web")):
    if path not in sys.path:
        sys.path.insert(0, path)

# These resolve only after the path setup above.
from llm_benchmark_suite import LLMModelBenchmark  # noqa: E402
from multistep_benchmark import MultiStepBenchmark  # noqa: E402
from web.benchmark_jobs import BenchmarkRunStore, apply_event, utc_now  # noqa: E402
from web.shared_llm_benchmark import SharedLLMModelBenchmark  # noqa: E402

STORE = BenchmarkRunStore()
SHARED_BENCHMARK = SharedLLMModelBenchmark()
GENERAL_BENCHMARK = LLMModelBenchmark()
MULTISTEP_BENCHMARK = MultiStepBenchmark()

POLL_SECONDS = 2.0
HEARTBEAT_SECONDS = 5.0


def log(message: str) -> None:
    print(f"[benchmark-runner] {message}", flush=True)


def _proxy_headers() -> dict[str, str]:
    key = os.getenv("ALPACA_API_KEY", "").strip()
    if not key:
        return {}
    return {"Authorization": f"Bearer {key}", "X-API-Key": key}


def _signal_proxy(active: bool, models: list[str] | None = None, run_id: str | None = None) -> None:
    """Best-effort exclusive-card signal, independent of the web process.

    The web app normally does this from its progress bridge.  Doing it here too
    means a web restart in the middle of a run does not drop the proxy's
    benchmark protection.
    """
    url = os.getenv("PROXY_URL", "http://host.docker.internal:11434")
    payload: dict[str, Any] = {"active": bool(active)}
    if models:
        payload["model"] = models[0]
    if run_id:
        payload["run_id"] = run_id
    try:
        with httpx.Client(timeout=3.0) as client:
            client.post(f"{url}/admin/benchmark/active", json=payload, headers=_proxy_headers())
    except Exception as exc:
        log(f"could not signal proxy exclusive mode: {exc}")


class JobRunner:
    """Execute one claimed job and mirror its progress into the shared store."""

    def __init__(self, job: dict[str, Any], job_path: Path) -> None:
        self.job = job
        self.job_path = job_path
        self.run_id = str(job.get("run_id") or job_path.stem)
        self.job_type = str(job.get("type") or "")
        self.payload = job.get("payload") or {}
        self.cancel_event = threading.Event()
        self.status: dict[str, Any] = {
            "run_id": self.run_id,
            "status": "running",
            "type": self.job_type,
            "models": list(self.payload.get("models") or []),
            "use_proxy": self.payload.get("use_proxy", True),
            "tests_completed": 0,
            "total_tests": 0,
            "current_model": None,
            "current_test": None,
            "current_category": None,
            "results": [],
            "test_results": [],
            "start_time": utc_now(),
            "saved_as": None,
            "error": None,
            "pid": os.getpid(),
        }
        self._stop_heartbeat = threading.Event()
        STORE.write_active(self.status)
        _signal_proxy(True, models=self.status["models"], run_id=self.run_id)
        threading.Thread(target=self._heartbeat, name="benchmark-heartbeat", daemon=True).start()
        threading.Thread(target=self._watch_cancel, name="benchmark-cancel-watch", daemon=True).start()

    def _heartbeat(self) -> None:
        while not self._stop_heartbeat.wait(HEARTBEAT_SECONDS):
            try:
                active = STORE.read_active() or {}
                if active.get("run_id") == self.run_id and active.get("status") == "running":
                    active["updated_at"] = utc_now()
                    STORE.write_active(active)
            except Exception as exc:  # heartbeat must never kill a run
                log(f"heartbeat write failed: {exc}")

    def _watch_cancel(self) -> None:
        while not self._stop_heartbeat.wait(1.0):
            try:
                if STORE.kill_requested(self.run_id):
                    self._force_exit()
                    return
                if STORE.cancel_requested(self.run_id):
                    self.cancel_event.set()
                    return
            except Exception:
                return

    def _force_exit(self) -> None:
        """Terminate the worker process and finalize the job as killed.

        The web route normally kills this container from outside; this path is
        the fallback when Docker is unavailable, and also makes the kill
        immediate when the benchmark is emitting progress.
        """
        log(f"job {self.run_id} force-killed by user")
        try:
            self.status.update(
                {
                    "status": "killed",
                    "error": "Killed by user",
                    "current_model": None,
                    "current_test": None,
                    "current_category": None,
                }
            )
            STORE.write_active(self.status)
            STORE.finish(self.job_path, "killed", error="Killed by user")
        except Exception as exc:
            log(f"could not finalize killed job {self.run_id}: {exc}")
        with contextlib.suppress(Exception):
            _signal_proxy(False, models=self.status.get("models"), run_id=self.run_id)
        # os._exit bypasses the JobRunner finally block, so the cleanup above
        # is deliberately explicit.  Docker's restart policy brings the worker
        # back for the next queued job.
        os._exit(137)

    def emit(self, event: str, data: dict[str, Any]) -> None:
        """Progress callback used by every benchmark type."""
        if STORE.kill_requested(self.run_id):
            self._force_exit()
        try:
            STORE.append_event(self.run_id, event, data or {})
        except Exception as exc:
            log(f"event write failed for {self.run_id}: {exc}")
        self.status = apply_event(self.status, event, data or {})
        self.status["updated_at"] = utc_now()
        try:
            STORE.write_active(self.status)
        except Exception as exc:
            log(f"status write failed for {self.run_id}: {exc}")
        if STORE.cancel_requested(self.run_id):
            self.cancel_event.set()

    async def _run_shared_llm(self) -> dict[str, Any]:
        return await SHARED_BENCHMARK.run_shared_llm_benchmarks(
            models=list(self.payload.get("models") or []),
            use_proxy=bool(self.payload.get("use_proxy", True)),
            progress_callback=self.emit,
            cancel_event=self.cancel_event,
            task_ids=self.payload.get("test_ids") or None,
            custom_keys=self.payload.get("custom_keys") or None,
            repeats=int(self.payload.get("repeats") or 1),
        )

    async def _run_general(self) -> dict[str, Any]:
        return await GENERAL_BENCHMARK.run_model_benchmarks(
            models=list(self.payload.get("models") or []),
            use_proxy=bool(self.payload.get("use_proxy", True)),
            progress_callback=self.emit,
            cancel_event=self.cancel_event,
            test_ids=self.payload.get("test_ids") or None,
            resume=bool(self.payload.get("resume", False)),
            groups=self.payload.get("groups") or None,
            tiers=self.payload.get("tiers") or None,
        )

    async def _run_multistep(self) -> dict[str, Any]:
        return await MULTISTEP_BENCHMARK.run_multistep_benchmarks(
            models=list(self.payload.get("models") or []),
            use_proxy=bool(self.payload.get("use_proxy", True)),
            progress_callback=self.emit,
            cancel_event=self.cancel_event,
            workflow_ids=self.payload.get("workflow_ids") or None,
            custom_keys=self.payload.get("custom_keys") or None,
        )

    def run(self) -> None:
        try:
            if self.job_type == "shared_llm":
                result = asyncio.run(self._run_shared_llm())
            elif self.job_type == "general":
                result = asyncio.run(self._run_general())
            elif self.job_type == "multistep":
                result = asyncio.run(self._run_multistep())
            else:
                raise ValueError(f"unknown benchmark job type {self.job_type!r}")

            result = result or {}
            status = str(result.get("status") or ("cancelled" if self.cancel_event.is_set() else "completed"))
            saved_as = result.get("saved_as")
            self.status.update(
                {
                    "status": status,
                    "saved_as": saved_as,
                    "current_model": None,
                    "current_test": None,
                    "current_category": None,
                }
            )
            STORE.write_active(self.status)
            STORE.finish(self.job_path, status, saved_as=saved_as)
            log(f"job {self.run_id} finished: {status} ({saved_as or 'no saved file'})")
        except BaseException as exc:
            detail = traceback.format_exc()
            log(f"job {self.run_id} failed: {exc}\n{detail}")
            with contextlib.suppress(Exception):
                self.emit("benchmark_error", {"error": str(exc), "traceback": detail[:4000]})
            self.status.update(
                {
                    "status": "failed",
                    "error": str(exc),
                    "current_model": None,
                    "current_test": None,
                    "current_category": None,
                }
            )
            with contextlib.suppress(Exception):
                STORE.write_active(self.status)
            try:
                STORE.finish(self.job_path, "failed", error=str(exc))
            except Exception as finish_exc:
                log(f"could not finalize failed job {self.run_id}: {finish_exc}")
        finally:
            self._stop_heartbeat.set()
            _signal_proxy(False, models=self.status.get("models"), run_id=self.run_id)


def main() -> None:
    log(f"started; runs dir={STORE.root.resolve()}")
    STORE.recover_stale()
    while True:
        claimed = STORE.claim_next()
        if not claimed:
            time.sleep(POLL_SECONDS)
            continue
        job, job_path = claimed
        log(f"claimed {job.get('run_id')} ({job.get('type')})")
        JobRunner(job, job_path).run()


if __name__ == "__main__":
    main()
