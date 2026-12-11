"""The curator as an Alpaca service: ``python -m curator serve``.

A small HTTP layer over :class:`curator.api.CuratorAPI`. It reads the same
SQLite store the CLI writes, so the dashboard and other Alpaca services see
route health, the catalog, curated selections, and jobs without shelling out.

The service is published on the host loopback only (``127.0.0.1:11436`` in
docker-compose.yml) and reached by name on the compose network. When
``CURATOR_TOKEN`` is set every endpoint except ``/health`` requires
``Authorization: Bearer <token>``.

Endpoints::

    GET  /health                      liveness, version, store path
    GET  /api/routes                  persisted catalog
    GET  /api/route-health            sanitized probe state per route
    POST /api/catalog/refresh         rediscover OpenCode, online and local routes
    POST /api/curate                  ranked selection for a set of constraints
    GET  /api/jobs                    jobs, newest first
    GET  /api/jobs/{job_id}           one job
    GET  /api/jobs/{job_id}/events    persisted events, ?after=<sequence>

Curating never spends money and never launches a harness: it only ranks.
"""

from __future__ import annotations

import hmac
import os
from dataclasses import asdict, fields
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from . import __version__
from .api import CuratorAPI
from .policy import Constraints
from .store import Store

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 11436

# Constraint fields a caller may set. task_text stays in memory only and is
# never written to a selection, so it is accepted like the others.
CONSTRAINT_FIELDS = {field.name for field in fields(Constraints)}


def _token() -> str:
    return os.environ.get("CURATOR_TOKEN", "").strip()


def require_token(request: Request) -> None:
    """Bearer check when a token is configured; open on a loopback-only bind."""
    expected = _token()
    if not expected:
        return
    header = request.headers.get("authorization", "")
    supplied = header[7:].strip() if header.lower().startswith("bearer ") else ""
    if not supplied or not hmac.compare_digest(supplied, expected):
        raise HTTPException(status_code=401, detail="curator token required")


def constraints_from(body: dict[str, Any]) -> Constraints:
    """Build constraints from a request body, rejecting unknown keys."""
    unknown = sorted(set(body) - CONSTRAINT_FIELDS)
    if unknown:
        raise HTTPException(status_code=422, detail=f"unknown constraint fields: {', '.join(unknown)}")
    try:
        return Constraints(**body)
    except TypeError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def create_app(api: CuratorAPI | None = None, *, store: Store | None = None) -> FastAPI:
    """The FastAPI app. Tests pass an API built on a temporary store."""
    curator = api or CuratorAPI(store or Store())
    app = FastAPI(title="Alpaca curator", version=__version__)
    app.state.curator = curator
    auth = [Depends(require_token)]

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "service": "alpaca-curator", "version": __version__,
                "auth": bool(_token()), "db": str(curator.store.path)}

    @app.get("/api/routes", dependencies=auth)
    def routes() -> dict[str, Any]:
        rows = curator.catalog_snapshot()
        return {"count": len(rows), "routes": rows}

    @app.get("/api/route-health", dependencies=auth)
    def route_health() -> dict[str, Any]:
        rows = curator.health()
        return {"count": len(rows), "routes": rows}

    @app.post("/api/catalog/refresh", dependencies=auth)
    def refresh() -> dict[str, Any]:
        return asdict(curator.refresh_catalog())

    @app.post("/api/curate", dependencies=auth)
    async def curate(request: Request) -> dict[str, Any]:
        try:
            body = await request.json()
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="body must be a JSON object") from exc
        if not isinstance(body, dict):
            raise HTTPException(status_code=422, detail="body must be a JSON object")
        selection = curator.curate(constraints_from(body))
        return selection.as_dict()

    @app.get("/api/jobs", dependencies=auth)
    def jobs() -> dict[str, Any]:
        rows = curator.jobs()
        return {"count": len(rows), "jobs": rows}

    @app.get("/api/jobs/{job_id}", dependencies=auth)
    def job(job_id: str) -> dict[str, Any]:
        row = curator.job(job_id)
        if row is None:
            raise HTTPException(status_code=404, detail="no such job")
        return row

    @app.get("/api/jobs/{job_id}/events", dependencies=auth)
    def job_events(job_id: str, after: int = 0) -> dict[str, Any]:
        if curator.job(job_id) is None:
            raise HTTPException(status_code=404, detail="no such job")
        events = curator.job_events(job_id, after)
        return {"job_id": job_id, "count": len(events), "events": events}

    @app.exception_handler(KeyError)
    async def missing(_request: Request, exc: KeyError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": f"not found: {exc}"})

    return app


def serve(host: str | None = None, port: int | None = None, store: Store | None = None) -> None:
    """Run the service with uvicorn (single process: SQLite is the state)."""
    import uvicorn

    app = create_app(store=store)
    uvicorn.run(
        app,
        host=host or os.environ.get("CURATOR_HOST", DEFAULT_HOST),
        port=int(port or os.environ.get("CURATOR_PORT", DEFAULT_PORT)),
        log_level="info",
    )
