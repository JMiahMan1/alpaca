"""A real server for the Work done tab, on a made-up store.

The brief asks for a Playwright test against a real server, not mocked
fetches. This harness starts the actual curator FastAPI app
(:func:`curator.server.create_app`) on a seeded store and a small relay that
serves the real Curator markup from ``web/templates/index.html`` plus the
real static assets, and forwards ``/api/curator/*`` to the curator app. The
test then drives the page the same way a person does: open the Curator tab,
click "Work done", read the numbers.
"""

from __future__ import annotations

import json
import os
import re
import socket
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
from fastapi import FastAPI, Request

ROOT = Path(__file__).resolve().parent.parent
WEB_STATIC = ROOT / "web" / "static"
TEMPLATE = ROOT / "web" / "templates" / "index.html"

TOKEN = "test-token"


# ------------------------------------------------------------------- the store


def _iso(dt: datetime) -> str:
    return dt.astimezone(UTC).isoformat(timespec="microseconds")


def seed_work_store(store) -> None:
    """A made-up history: finished features across days, projects, and edges."""
    now = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
    today = datetime(now.year, now.month, now.day, tzinfo=UTC)

    def add_job(job_id, worktree, created_at, *, title=None, project=None, stats=None):
        store.execute(
            "INSERT INTO jobs (id, repo_id, worktree, state, created_at, updated_at, title,"
            " plan_item, project, commits_on_finish, lines_added_on_finish, lines_removed_on_finish,"
            " files_changed_on_finish, work_seconds_on_finish, work_excluded_shas_json)"
            " VALUES (?, 'local', ?, 'done', ?, ?, ?, NULL, ?, ?, ?, ?, ?, ?, NULL)",
            (job_id, worktree, created_at, created_at, title, project,
             None if stats is None else stats.get("commits"),
             None if stats is None else stats.get("lines_added"),
             None if stats is None else stats.get("lines_removed"),
             None if stats is None else stats.get("files_changed"),
             None if stats is None else stats.get("work_seconds")),
        )

    seq = [0]

    def add_event(job_id, etype, payload, when):
        store.execute(
            "INSERT INTO job_events (job_id, sequence, type, payload_json, created_at)"
            " VALUES (?, ?, ?, ?, ?)",
            (job_id, seq[0], etype, json.dumps(payload), when),
        )
        seq[0] += 1

    def add_review(job_id, decision, when, note=None):
        evidence = json.dumps({"note": note}) if note else None
        store.execute(
            "INSERT INTO reviews (job_id, round, decision, diff_sha, reviewer_route_id, findings_path, ci_evidence_json, created_at)"
            " VALUES (?, 1, ?, ?, ?, ?, ?, ?)",
            (job_id, decision, None, None, None, evidence, when),
        )

    def add_attempt(attempt_id, job_id, route_id, started, ended):
        store.execute(
            "INSERT INTO attempts (id, job_id, route_id, attempt_number, started_at, ended_at)"
            " VALUES (?, ?, ?, 1, ?, ?)",
            (attempt_id, job_id, route_id, started, ended),
        )

    for rid, native in (("route_a", "z-ai/glm-5.3-flash-free"), ("route_b", "qwen/qwen3.6-35b")):
        store.execute("INSERT INTO providers (id, adapter, created_at) VALUES (?, 'test', ?)",
                      (f"prov_{rid}", _iso(now - timedelta(days=30))))
        store.execute("INSERT INTO models (id, created_at) VALUES (?, ?)",
                      (f"mod_{rid}", _iso(now - timedelta(days=30))))
        store.execute(
            "INSERT INTO routes (id, provider_id, model_id, native_id, first_seen_at, last_seen_at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (rid, f"prov_{rid}", f"mod_{rid}", native,
             _iso(now - timedelta(days=30)), _iso(now - timedelta(days=30))),
        )

    def finish(job_id, wt, created, accepted_at, title, project, stats, note=None, pr=None, route="route_a"):
        add_job(job_id, wt, created, title=title, project=project, stats=stats)
        add_event(job_id, "REVIEWED", {"decision": "accepted"}, accepted_at)
        add_review(job_id, "accepted", accepted_at, note=note)
        add_attempt(f"att_{job_id}", job_id, route, created, accepted_at)
        if pr:
            add_event(job_id, "PUSHED_RECONCILED",
                      {"decision": "committed_and_pushed",
                       "base_ref": "origin/main",
                       "note": f"merged via https://github.com/JMiahMan1/alpaca/pull/{pr}"},
                      min(accepted_at + timedelta(minutes=5), now))

    def _past(minutes_ago: float) -> datetime:
        """A moment today, always before now: the API never shows the future."""
        return max(now - timedelta(minutes=minutes_ago), today)

    # Today: two features, one with a PR, one with a long title and long note.
    t1_at = _past(20)
    finish("t1", "/repos/alpaca-fix-tab", t1_at - timedelta(hours=2), t1_at,
           "Fix the settings tab overflow on small screens", "alpaca",
           {"commits": 3, "lines_added": 120, "lines_removed": 40, "files_changed": 5,
            "work_seconds": 7200},
           note="Clean diff, tests pass.", pr=101)
    t2_at = _past(45)
    finish("t2", "/repos/sharedllm-voice", t2_at - timedelta(hours=2), t2_at,
           "A very long feature title that should wrap onto several lines on every screen"
           " size, from the narrow phone to the widest desktop, without ever breaking the"
           " layout, clipping a single word, or pushing a neighbouring card out of place"
           " anywhere in the page at all", "sharedllm",
           {"commits": 1, "lines_added": 30, "lines_removed": 2, "files_changed": 2,
            "work_seconds": 3600},
           note=("This is a deliberately long verdict note that must collapse behind"
                 " a Read more control on every screen size. " * 4),
           route="route_b")

    # Yesterday: one feature plus one job with no saved numbers (unknown lines).
    yest = today - timedelta(days=1)
    finish("y1", "/repos/alpaca-audio-loop", yest + timedelta(hours=3), yest + timedelta(hours=6),
           "Seamless loop points for the podcast mixer", "alpaca",
           {"commits": 2, "lines_added": 85, "lines_removed": 12, "files_changed": 3,
            "work_seconds": 10800}, pr=99)
    add_job("u1", "/repos/sharedllm-notes", yest + timedelta(hours=7), title="No saved numbers",
            project="sharedllm", stats=None)
    add_event("u1", "REVIEWED", {"decision": "accepted"}, yest + timedelta(hours=9))
    add_review("u1", "accepted", yest + timedelta(hours=9))
    add_attempt("att_u1", "u1", "route_a", yest + timedelta(hours=7), yest + timedelta(hours=9))

    # Three days ago: two features. Eight days ago: one (last week's baseline).
    d3 = today - timedelta(days=3)
    finish("d3a", "/repos/calendar-dst", d3 + timedelta(hours=1), d3 + timedelta(hours=5),
           "Keep the calendar right across a clock change", "calendar",
           {"commits": 4, "lines_added": 200, "lines_removed": 60, "files_changed": 8,
            "work_seconds": 14400})
    finish("d3b", "/repos/alpaca-image-studio", d3 + timedelta(hours=2), d3 + timedelta(hours=4),
           "Seed reuse for the image studio refine step", "alpaca",
           {"commits": 2, "lines_added": 90, "lines_removed": 25, "files_changed": 4,
            "work_seconds": 5400}, pr=88)
    d8 = today - timedelta(days=8)
    finish("d8a", "/repos/qemulauncher-cwd", d8 + timedelta(hours=1), d8 + timedelta(hours=3),
           "Remember the working directory between launches", "qemulauncher",
           {"commits": 2, "lines_added": 60, "lines_removed": 10, "files_changed": 2,
            "work_seconds": 7200})


# -------------------------------------------------------------------- servers


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _curator_view_markup() -> str:
    """The real Curator markup from the dashboard template, verbatim."""
    text = TEMPLATE.read_text(encoding="utf-8")
    start = text.index('<div id="view-curator"')
    end = text.index("<!-- VIEW 4.5: IMAGE STUDIO")
    return text[start:end]


_CSS_RE = re.compile(r'<link rel="stylesheet" href="([^"]+)"')


def harness_html() -> str:
    """The page the browser loads: the real Curator tab, nothing else."""
    view = _curator_view_markup()
    css_links = "\n".join(
        f'    <link rel="stylesheet" href="{href}">' for href in _CSS_RE.findall(TEMPLATE.read_text(encoding="utf-8"))
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Curator harness</title>
{css_links}
    <style>
        body {{ margin: 0; background: #0b1220; color: #e2e8f0; font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }}
        .nav-tab {{ min-height: 44px; }}
    </style>
</head>
<body>
    <nav>
        <button id="tab-btn-curator" class="nav-tab" role="tab" aria-selected="true" data-tab="curator">🧭 Curator</button>
    </nav>
{view}
    <script src="/static/js/curator.js"></script>
    <script src="/static/js/curator-lessons.js"></script>
    <script src="/static/js/curator-work.js"></script>
    <script>
        // The dashboard dispatches this when a person opens the Curator tab;
        // the harness dispatches it on load and on the tab button.
        const openCurator = () => {{
            window.location.hash = '#work';
            const view = document.getElementById('view-curator');
            if (view) view.classList.remove('d-none');
            document.dispatchEvent(new CustomEvent('tabChanged', {{ detail: 'curator' }}));
        }};
        document.getElementById('tab-btn-curator').addEventListener('click', openCurator);
        window.addEventListener('DOMContentLoaded', () => setTimeout(openCurator, 50));
    </script>
</body>
</html>
"""


def build_relay(curator_port: int):
    """The FastAPI app: the page, the real static assets, and the API relay."""
    from starlette.responses import HTMLResponse, JSONResponse
    from starlette.staticfiles import StaticFiles

    app = FastAPI()

    @app.get("/")
    async def index(request: Request) -> HTMLResponse:
        return HTMLResponse(harness_html())

    @app.api_route("/api/curator/{path:path}", methods=["GET", "POST"])
    async def api_relay(request: Request, path: str):
        headers = {"Authorization": f"Bearer {TOKEN}"}
        target_url = f"http://127.0.0.1:{curator_port}/health" if path == "health" else f"http://127.0.0.1:{curator_port}/api/{path}"
        answer = httpx.request(
            request.method, target_url, headers=headers,
            content=(await request.body()) if request.method in ("POST", "PUT", "PATCH") else None,
            timeout=30.0,
        )
        return JSONResponse(answer.json(), status_code=answer.status_code)

    app.mount("/static", StaticFiles(directory=WEB_STATIC), name="static")

    return app


class WorkHarness:
    """Both servers, with their ports; use as a context manager."""

    def __init__(self, db_path: Path):
        from curator.server import create_app
        from curator.store import Store

        # Remove existing db to ensure clean slate
        if db_path.exists():
            db_path.unlink()
        self.store = Store(db_path)
        seed_work_store(self.store)
        os.environ["CURATOR_TOKEN"] = TOKEN
        self.curator_port = _free_port()
        self.relay_port = _free_port()
        self.curator_app = create_app(store=self.store)
        self.relay_app = build_relay(self.curator_port)
        self._threads: list[threading.Thread] = []

    def __enter__(self) -> WorkHarness:
        import uvicorn

        config = uvicorn.Config(self.curator_app, host="127.0.0.1", port=self.curator_port,
                                log_level="warning")
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        self._threads.append(thread)

        relay_config = uvicorn.Config(self.relay_app, host="127.0.0.1", port=self.relay_port,
                                      log_level="warning")
        relay_server = uvicorn.Server(relay_config)
        thread = threading.Thread(target=relay_server.run, daemon=True)
        thread.start()
        self._threads.append(thread)

        for port in (self.curator_port, self.relay_port):
            for _ in range(100):
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                        break
                except OSError:
                    time.sleep(0.1)
        return self

    def __exit__(self, *_exc) -> None:
        self.store.close()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.relay_port}"
