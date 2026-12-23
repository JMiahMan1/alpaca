"""The curator CLI: ``python -m curator``.

Phase 1 commands::

    python -m curator run --brief <path> --worktree <path> [options]
    python -m curator watch <job-id> [options]
    python -m curator catalog refresh
    python -m curator health
    python -m curator probe --route <route-id> --tier text|tool_call
    python -m curator jobs
    python -m curator events <job-id>
    python -m curator sweep [--dry-run]
    python -m curator serve [--host 127.0.0.1] [--port 11436]
    python -m curator reminders list|create|cancel|subscriptions

The run command is an API client, not a second database writer. It accepts a
preferred free model and never a paid first model. Events are persisted first
and then projected: structured JSON lines, plus the compatibility lines
(``COMMIT``, ``IDLE15m``, ``STALL_CHECK``, ``STALLED``, ``RESTARTED``,
``DONE``, ``FAILED``, ``HEARTBEAT``) that replace the old shell watchers.
With ``--json`` only the structured events are printed, one per line, each
starting with ``{"event"``.
"""

from __future__ import annotations

import argparse
import json
import signal
from collections.abc import Callable, Sequence
from typing import Any

from . import __version__
from .api import HARNESS_NAMES, CuratorAPI, RunRequest, job_artifact_dir, make_harness_launcher
from .events import event_line, event_payload
from .harness import OpenCodeClient
from .pi_client import PiClient
from .store import Store
from .supervisor import TERMINAL_STATES


class RunInterrupted(Exception):
    """A termination signal arrived while the run was in flight.

    The SIGTERM handler raises this so the CLI can mark its job and attempt
    terminal before exiting, instead of being killed outright and leaving a
    live job row behind for nobody to finish.
    """

    def __init__(self, signum: int) -> None:
        super().__init__(f"run terminated by signal {signum}")
        self.signum = signum


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="curator", description="Alpaca model curator (phase 1)")
    parser.add_argument("--db", default=None, help="SQLite path (default: data/curator/curator.db or $CURATOR_DB)")
    parser.add_argument("--json", action="store_true", help="print structured JSON events only")
    parser.add_argument("--version", action="version", version=f"curator {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run a brief in a worktree under supervision")
    run.add_argument("--brief", required=True, help="path to the brief file")
    run.add_argument("--worktree", required=True, help="canonical worktree path")
    run.add_argument("--model", default=None, help="preferred free native model ID")
    run.add_argument("--kind", default="backend_agentic", help="task kind")
    run.add_argument("--lane", type=int, default=3, help="priority lane (1 harness, 2 CI, 3 UI, 4 docs)")
    run.add_argument("--priority", type=int, default=3, help="lower is more urgent")
    run.add_argument("--privacy", default="private", choices=["private", "dev"])
    run.add_argument("--allow-paid", action="store_true", help="consider approved paid last resorts")
    run.add_argument("--min-context", type=int, default=None)
    run.add_argument("--vision", action="store_true")
    run.add_argument("--small-fix", action="store_true")
    run.add_argument("--owner-scope", default="", help="credential scope, for example an agy job")
    run.add_argument("--requested-by", default="cli")
    run.add_argument(
        "--harness",
        default="opencode",
        choices=list(HARNESS_NAMES),
        help="harness the job runs on (default: opencode)",
    )

    watch = sub.add_parser("watch", help="watch a job's persisted events")
    watch.add_argument("job_id")
    watch.add_argument("--poll", type=float, default=5.0)
    watch.add_argument("--heartbeat", type=float, default=60.0)
    watch.add_argument("--once", action="store_true", help="print current events and exit")

    catalog = sub.add_parser("catalog", help="route discovery")
    catalog_sub = catalog.add_subparsers(dest="catalog_command", required=True)
    catalog_sub.add_parser("refresh", help="union OpenCode, online providers, and local models")
    catalog_sub.add_parser("list", help="print the persisted catalog")

    sub.add_parser("health", help="print sanitized route health")

    probe = sub.add_parser("probe", help="run one synthetic probe or direct probe all providers")
    probe.add_argument("--route", help="route ID (required unless --all)")
    probe.add_argument("--tier", default="text", choices=["text", "tool_call", "direct_text", "direct_tool_call"])
    probe.add_argument("--all", action="store_true", help="run direct probes for all configured providers")

    sub.add_parser("jobs", help="list jobs")

    events = sub.add_parser("events", help="print a job's persisted events")
    events.add_argument("job_id")

    sweep = sub.add_parser("sweep", help="session cleanup sweep")
    sweep.add_argument("--dry-run", action="store_true")

    maintenance = sub.add_parser("maintenance", help="maintenance mode: drain, status, cancel, backup, restore")
    maintenance_sub = maintenance.add_subparsers(dest="maintenance_command", required=True)
    maintenance_drain = maintenance_sub.add_parser("drain", help="enter maintenance drain mode")
    maintenance_drain.add_argument("--minutes", type=int, default=10, help="minutes to wait for running jobs (1-1440)")
    maintenance_drain.add_argument("--reason", default="maintenance drain", help="reason for drain")
    maintenance_drain.add_argument("--after-restart", choices=["resume", "stay"], default="resume", help="behavior after restart: resume (clear drain) or stay (keep draining)")
    maintenance_sub.add_parser("status", help="show maintenance status")
    maintenance_sub.add_parser("cancel", help="cancel maintenance drain mode")
    maintenance_sub.add_parser("backup", help="create a database backup")
    maintenance_sub.add_parser("backups", help="list database backups")
    maintenance_restore = maintenance_sub.add_parser("restore", help="restore database from backup")
    maintenance_restore.add_argument("file", help="backup file to restore")

    serve = sub.add_parser("serve", help="run the curator HTTP service (default 127.0.0.1:11436)")
    serve.add_argument("--host", default=None, help="bind address (default $CURATOR_HOST or 127.0.0.1)")
    serve.add_argument("--port", type=int, default=None, help="port (default $CURATOR_PORT or 11436)")

    reminders = sub.add_parser("reminders", help="session reminders and job-event subscriptions")
    reminders_sub = reminders.add_subparsers(dest="reminders_command", required=True)
    reminders_list = reminders_sub.add_parser("list", help="list reminders, newest first")
    reminders_list.add_argument("--status", default=None)
    reminders_list.add_argument("--harness", default=None, choices=list(HARNESS_NAMES))
    reminders_list.add_argument("--session-id", default=None)
    reminders_list.add_argument("--job-id", default=None)
    reminders_list.add_argument("--limit", type=int, default=50)
    reminders_create = reminders_sub.add_parser("create", help="schedule one reminder")
    reminders_create.add_argument("--harness", required=True, choices=list(HARNESS_NAMES))
    reminders_create.add_argument("--session-id", required=True)
    reminders_create.add_argument("--text", required=True)
    reminders_create.add_argument(
        "--cwd",
        default=None,
        help="optional informational delivery working directory (resolved at send time)",
    )
    reminders_create.add_argument("--job-id", default=None)
    reminders_create.add_argument("--delivery", default="queue", choices=["steer", "queue", "follow_up"])
    reminders_create.add_argument("--due-in", type=float, default=None, help="seconds from now (default: now)")
    reminders_create.add_argument("--repeat-s", type=int, default=None, help="repeat every N seconds")
    reminders_create.add_argument("--created-by", default="cli")
    reminders_cancel = reminders_sub.add_parser("cancel", help="cancel a pending or queued reminder")
    reminders_cancel.add_argument("reminder_id")
    subs_list = reminders_sub.add_parser("subscriptions", help="list job-event subscriptions")
    subs_list.add_argument("--status", default=None)
    subs_list.add_argument("--session-id", default=None)

    look = sub.add_parser("look", help="ask the local vision model about an image (or compare two)")
    look.add_argument("images", nargs="+", help="image file(s) (png, jpg, webp)")
    look.add_argument("question", nargs="?", default=None, help="question to ask (default: describe screen)")
    look.add_argument("--worktree", default=None, help="explicit worktree path")

    return parser


def build_api(
    args: argparse.Namespace,
    *,
    store: Store | None = None,
    printer: Callable[[str], None] | None = None,
    on_event: Callable[[str, dict[str, Any]], None] | None = None,
) -> CuratorAPI:
    store = store or Store(args.db)
    harness = OpenCodeClient()
    # OpenCode stays the default harness; PI is registered for jobs that ask
    # for it. Building a PiClient starts nothing: it only resolves paths.
    return CuratorAPI(
        store,
        harness=harness,
        harnesses={"opencode": harness, "pi": PiClient()},
        printer=printer,
        on_event=on_event,
    )


def _print_json(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, sort_keys=True), flush=True)


def _make_printer(json_only: bool) -> Callable[[str], None] | None:
    if json_only:
        return None

    def printer(line: str) -> None:
        print(line, flush=True)

    return printer


def _json_event_sink() -> Callable[[str, dict[str, Any]], None]:
    def on_event(event_type: str, payload: dict[str, Any]) -> None:
        print(event_line(event_type, payload), flush=True)

    return on_event


def cmd_run(args: argparse.Namespace, store: Store) -> int:
    api = build_api(args, store=store, printer=_make_printer(args.json), on_event=_json_event_sink())
    # Resolve the harness before the job row exists: an unregistered harness
    # must fail before anything durable is written.
    harness = api.harness_for(args.harness)
    if harness is None:
        raise RuntimeError(f"unknown harness {args.harness!r}: not registered with the curator")
    request = RunRequest(
        brief_path=args.brief,
        worktree=args.worktree,
        kind=args.kind,
        lane=args.lane,
        priority=args.priority,
        privacy=args.privacy,
        model=args.model,
        free_only=not args.allow_paid,
        max_cost_microusd=0,
        min_context=args.min_context,
        needs_vision=args.vision,
        small_fix=args.small_fix,
        owner_scope=args.owner_scope,
        requested_by=args.requested_by,
        harness=args.harness,
    )
    job_id = api.supervisor.create_job(
        worktree=args.worktree,
        brief_path=args.brief,
        kind=args.kind,
        lane=args.lane,
        priority=args.priority,
        privacy=args.privacy,
        requested_by=args.requested_by,
        requested_model=args.model,
        min_context=args.min_context,
        needs_vision=args.vision,
        small_fix=args.small_fix,
        owner_scope=args.owner_scope,
        harness=args.harness,
    )
    # This process runs one job: the supervisor drives the harness the job
    # names, and its launcher starts attempts through that same client.
    api.supervisor.harness = harness
    log_dir = str(job_artifact_dir(job_id) / "attempts")
    api.supervisor.launcher = make_harness_launcher(harness, worktree=args.worktree, log_dir=log_dir)

    def _on_term(signum: int, _frame: Any) -> None:
        raise RunInterrupted(signum)

    previous_term: Any = None
    signal_code: int | None = None
    status = ""
    try:
        previous_term = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, _on_term)
    except (ValueError, OSError):  # not the main thread: keep the default handling
        previous_term = None
    try:
        outcome = api.run_job(request, job_id=job_id)
        status = outcome.status
    except RunInterrupted as exc:
        # Not a requested cancel: the run was told to stop, so it ends failed
        # with the reason recorded. A job already cancelling finishes as
        # cancelled instead, since a cancel was requested before the signal.
        status = api.supervisor.mark_interrupted(job_id, f"run terminated by signal {exc.signum}")
        signal_code = 128 + exc.signum
    except KeyboardInterrupt:
        status = api.supervisor.mark_interrupted(job_id, "interrupted by Ctrl-C")
        signal_code = 130
    finally:
        if previous_term is not None:
            signal.signal(signal.SIGTERM, previous_term)
        # Safety net: a detached run must never leave its job in a live state,
        # whatever exception or early return it exits through.
        try:
            job = api.supervisor.job(job_id)
            if job is not None and job["state"] not in TERMINAL_STATES:
                status = api.supervisor.mark_interrupted(job_id, "run exited without a terminal state")
        except Exception:  # marking is best effort; never mask the real error
            pass
    if not args.json:
        print(f"JOB {job_id} {status}", flush=True)
    if signal_code is not None:
        return signal_code
    return 0 if status in {"awaiting_review", "done"} else 1


def cmd_watch(args: argparse.Namespace, store: Store) -> int:
    api = build_api(args, store=store)

    def on_line(line: str) -> None:
        print(line, flush=True)

    if args.once:
        for event in api.job_events(args.job_id):
            on_line(
                event_line(
                    event["type"],
                    {
                        "job_id": args.job_id,
                        "sequence": event["sequence"],
                        "payload": event["payload"],
                        "created_at": event["created_at"],
                    },
                )
            )
        job = api.job(args.job_id)
        return 0 if job and job.get("state") in {"done", "failed", "awaiting_review", "cancelled"} else 1
    for _event in api.watch(
        args.job_id,
        poll_s=args.poll,
        heartbeat_s=args.heartbeat,
        on_line=on_line,
    ):
        pass
    return 0


def cmd_catalog(args: argparse.Namespace, store: Store) -> int:
    api = build_api(args, store=store)
    if args.catalog_command == "refresh":
        report = api.refresh_catalog()
        _print_json(
            {
                "event": "CATALOG_REFRESHED",
                "inserted": report.inserted,
                "updated": report.updated,
                "tombstoned": report.tombstoned,
                "routes": report.routes,
                "sources": [
                    {"source": item.source, "count": item.count, "errors": item.errors}
                    for item in report.sources
                ],
            }
        )
        return 0
    for route in api.catalog_snapshot():
        _print_json(
            {
                "route_id": route["id"],
                "native_id": route["native_id"],
                "provider": route["provider_id"],
                "free": bool(route["free"]),
                "privacy_class": route["privacy_class"],
                "context_tokens": route["context_tokens"],
                "context_provenance": route["context_provenance"],
                "tombstoned": bool(route["tombstoned"]),
            }
        )
    return 0


def cmd_health(args: argparse.Namespace, store: Store) -> int:
    api = build_api(args, store=store)
    for row in api.health():
        _print_json({"event": "HEALTH", **row})
    return 0


def cmd_probe(args: argparse.Namespace, store: Store) -> int:
    api = build_api(args, store=store)
    if args.all:
        results = api.probe_all_direct()
        for result in results:
            _print_json({"event": "PROBE_ALL", **result})
        return 0
    if not args.route:
        raise SystemExit("--route is required unless --all is used")
    _print_json({"event": "PROBE", **api.probe_route(args.route, args.tier)})
    return 0


def cmd_jobs(args: argparse.Namespace, store: Store) -> int:
    api = build_api(args, store=store)
    for job in api.jobs():
        _print_json({"event": "JOB", **job})
    return 0


def cmd_events(args: argparse.Namespace, store: Store) -> int:
    api = build_api(args, store=store)
    for event in api.job_events(args.job_id):
        _print_json(
            event_payload(
                event["type"],
                {
                    "job_id": args.job_id,
                    "sequence": event["sequence"],
                    "payload": event["payload"],
                    "created_at": event["created_at"],
                },
            )
        )
    return 0


def cmd_sweep(args: argparse.Namespace, store: Store) -> int:
    api = build_api(args, store=store)
    from .sessions import cleanup_sweep, record_sweep

    job_dirs = [job["worktree"] for job in api.jobs() if job.get("worktree")]
    # Every registered harness is swept: a PI job's sessions live in PI's
    # session directory, an OpenCode job's behind the OpenCode API.
    harnesses = dict(api.harnesses)
    if not harnesses and api.harness is not None:
        harnesses = {"opencode": api.harness}
    for name in sorted(harnesses):
        result = cleanup_sweep(harnesses[name], job_dirs=job_dirs, dry_run=args.dry_run)
        # A standalone sweep has no job to attach to: it lands in sweep_log,
        # not in a job's event list.
        record_sweep(store, result, dry_run=args.dry_run)
        _print_json({"event": "SWEEP", "harness": name, **result.as_dict(), "dry_run": args.dry_run})
    return 0


def cmd_maintenance(args: argparse.Namespace, store: Store) -> int:
    import time
    from pathlib import Path

    from .maintenance import (
        backup_database,
        cancel_drain,
        drain_status,
        list_backups,
        restore_database,
        start_drain,
    )

    if args.maintenance_command == "drain":
        result = start_drain(
            store,
            minutes=max(1, min(1440, args.minutes)),
            reason=args.reason,
            after_restart=args.after_restart,
        )
        _print_json(result)
        return 0

    if args.maintenance_command == "status":
        result = drain_status(store)
        _print_json(result)
        return 0

    if args.maintenance_command == "cancel":
        result = cancel_drain(store)
        _print_json(result)
        return 0

    if args.maintenance_command == "backup":
        # Create a backup with timestamp
        backup_dir = Path("data/curator/backups")
        backup_dir.mkdir(parents=True, exist_ok=True)
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        backup_path = backup_dir / f"curator-manual-{timestamp}.db"
        backup_database(store, backup_path)
        _print_json({"backup": str(backup_path)})
        return 0

    if args.maintenance_command == "backups":
        backups = list_backups()
        _print_json({"backups": backups})
        return 0

    if args.maintenance_command == "restore":
        # Restore refuses while service runs - check if drain is active or we're the only one
        # For CLI, we just do the restore
        restore_database(store, args.file)
        _print_json({"restored": args.file})
        return 0

    return 1


def cmd_serve(args: argparse.Namespace, store: Store) -> int:
    from .server import serve

    serve(args.host, args.port, store=store)
    return 0


def cmd_reminders(args: argparse.Namespace, store: Store) -> int:
    """Reminders and subscriptions straight from the store (section 16)."""
    import time as _time

    from .store import epoch_to_iso

    if args.reminders_command == "list":
        rows = store.list_reminders(
            status=args.status,
            harness=args.harness,
            session_id=args.session_id,
            job_id=args.job_id,
            limit=args.limit,
        )
        for row in rows:
            _print_json({"event": "REMINDER", **row})
        return 0
    if args.reminders_command == "create":
        row, created = store.create_reminder(
            harness=args.harness,
            session_id=args.session_id,
            text=args.text,
            cwd=args.cwd,
            job_id=args.job_id,
            delivery=args.delivery,
            due_at=epoch_to_iso(_time.time() + float(args.due_in or 0.0)),
            repeat_s=args.repeat_s,
            source="manual",
            created_by=args.created_by,
        )
        _print_json({"event": "REMINDER_CREATED", "created": created, **row})
        return 0
    if args.reminders_command == "cancel":
        existing = store.get_reminder(args.reminder_id)
        if existing is None:
            print("no such reminder", flush=True)
            return 1
        row = store.cancel_reminder(args.reminder_id)
        if row is None:
            print(f"reminder is {existing['status']}; it cannot be cancelled", flush=True)
            return 1
        _print_json({"event": "REMINDER_CANCELLED", **row})
        return 0
    rows = store.list_subscriptions(status=args.status, session_id=args.session_id)
    for row in rows:
        _print_json({"event": "SUBSCRIPTION", **row})
    return 0


def cmd_look(args: argparse.Namespace, store: Store) -> int:
    from .look import main as look_main

    # Convert namespace to argv for the look module's main
    argv = []
    if args.json:
        argv.append("--json")
    if args.worktree:
        argv.extend(["--worktree", args.worktree])
    argv.extend(args.images)
    if args.question is not None:
        argv.append(args.question)
    return look_main(argv)


def cmd_restore(args: argparse.Namespace, store: Store) -> int:
    """Restore the database from a backup file."""
    from pathlib import Path

    from .store import StoreError

    # Refuse to restore while the service runs (drain active)
    if store.maintenance_get("drain_active") == "1":
        print("cannot restore database while maintenance drain is active", flush=True)
        return 1

    source_file = args.file
    if not source_file:
        print("specify a backup file to restore", flush=True)
        return 1

    backup_path = Path(source_file)
    if not backup_path.is_file():
        print(f"backup file not found: {source_file}", flush=True)
        return 1

    # Check if service is running (no drain active, but service could be running)
    # For safety, we check if there are any running jobs
    running_jobs = store.fetchall(
        "SELECT id FROM jobs WHERE state IN ('running', 'cancelling', 'paused_checking', 'starting')"
    )
    if running_jobs:
        print(f"cannot restore database: {len(running_jobs)} job(s) are still running", flush=True)
        return 1

    # Try to restore
    try:
        store.restore_database(source_file)
        print(f"database restored from {source_file}", flush=True)
    except StoreError as e:
        print(f"restore failed: {e}", flush=True)
        return 1

    # Verify the restored database
    try:
        result = store.conn.execute("PRAGMA quick_check").fetchone()
        if result and result[0] == "ok":
            print("restored database integrity check: ok", flush=True)
        else:
            print(f"restored database integrity check: {result[0] if result else 'unknown'}", flush=True)
    except Exception as e:
        print(f"could not run integrity check: {e}", flush=True)

    return 0


COMMANDS = {
    "run": cmd_run,
    "watch": cmd_watch,
    "catalog": cmd_catalog,
    "health": cmd_health,
    "probe": cmd_probe,
    "jobs": cmd_jobs,
    "events": cmd_events,
    "sweep": cmd_sweep,
    "maintenance": cmd_maintenance,
    "serve": cmd_serve,
    "reminders": cmd_reminders,
    "look": cmd_look,
    "restore": cmd_restore,
}


def main(argv: Sequence[str] | None = None, *, store: Store | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    store = store or Store(args.db)
    handler = COMMANDS[args.command]
    return handler(args, store)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
