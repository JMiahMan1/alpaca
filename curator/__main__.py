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
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from . import __version__
from .api import CuratorAPI, RunRequest, job_artifact_dir
from .events import event_line, event_payload
from .harness import HarnessClient, OpenCodeClient
from .store import Store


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

    probe = sub.add_parser("probe", help="run one synthetic probe")
    probe.add_argument("--route", required=True, help="route ID")
    probe.add_argument("--tier", default="text", choices=["text", "tool_call"])

    sub.add_parser("jobs", help="list jobs")

    events = sub.add_parser("events", help="print a job's persisted events")
    events.add_argument("job_id")

    sweep = sub.add_parser("sweep", help="session cleanup sweep")
    sweep.add_argument("--dry-run", action="store_true")

    serve = sub.add_parser("serve", help="run the curator HTTP service (default 127.0.0.1:11436)")
    serve.add_argument("--host", default=None, help="bind address (default $CURATOR_HOST or 127.0.0.1)")
    serve.add_argument("--port", type=int, default=None, help="port (default $CURATOR_PORT or 11436)")
    return parser


def make_harness_launcher(
    harness: HarnessClient,
    *,
    worktree: str,
    log_dir: str,
) -> Callable[..., Any]:
    """Launch one harness run for an attempt, logging to the artifact dir."""

    def launcher(entry: Any, prompt: str, resume: bool, state: Any) -> Any:
        log_path = str(Path(log_dir) / f"{state.attempt_id}.log")
        state.log_path = log_path
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        carried = str(getattr(state, "continue_session_id", "") or "")
        # A throttled route's session continues on this model, so the work
        # already done in it is kept; otherwise a new session starts.
        handle = harness.run(entry.native_id, prompt, cwd=worktree, log_path=log_path, session_id=carried or None)
        state.session_id = carried
        return handle

    return launcher


def build_api(
    args: argparse.Namespace,
    *,
    store: Store | None = None,
    printer: Callable[[str], None] | None = None,
    on_event: Callable[[str, dict[str, Any]], None] | None = None,
) -> CuratorAPI:
    store = store or Store(args.db)
    harness = OpenCodeClient()
    return CuratorAPI(store, harness=harness, printer=printer, on_event=on_event)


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
    )
    job_id = api.supervisor.create_job(
        worktree=args.worktree,
        brief_path=args.brief,
        kind=args.kind,
        lane=args.lane,
        priority=args.priority,
        privacy=args.privacy,
        requested_by=args.requested_by,
    )
    log_dir = str(job_artifact_dir(job_id) / "attempts")
    api.supervisor.launcher = make_harness_launcher(api.harness, worktree=args.worktree, log_dir=log_dir)
    outcome = api.run_job(request, job_id=job_id)
    if not args.json:
        print(f"JOB {job_id} {outcome.status}", flush=True)
    return 0 if outcome.status in {"awaiting_review", "done"} else 1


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
    result = cleanup_sweep(api.harness, job_dirs=job_dirs, dry_run=args.dry_run)
    record_sweep(store, result)
    _print_json({"event": "SWEEP", **result.as_dict(), "dry_run": args.dry_run})
    return 0


def cmd_serve(args: argparse.Namespace, store: Store) -> int:
    from .server import serve

    serve(args.host, args.port, store=store)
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
    "serve": cmd_serve,
}


def main(argv: Sequence[str] | None = None, *, store: Store | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    store = store or Store(args.db)
    handler = COMMANDS[args.command]
    return handler(args, store)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
