"""SQLite core for the curator: migrations, transactions, and retention.

Standard-library SQLite at ``data/curator/curator.db`` (override with the
``CURATOR_DB`` environment variable), WAL mode, foreign keys on, and a schema
version. The curator service is the only writer; the CLI calls the API layer,
which is the only caller of this module in phase 1. Monetary values are integer
micro-USD and every timestamp is UTC ISO 8601.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import uuid
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path("data/curator/curator.db")

# Retention from section 4 of docs/MODEL_CURATOR.md. Capability observations
# and aggregate scores persist longer, so they are not swept here.
PROBE_RETENTION_DAYS = 90
VERBOSE_EVENT_RETENTION_DAYS = 30
JOB_METADATA_RETENTION_DAYS = 180

# Event types kept after the verbose window (state transitions), not the
# diagnostic tails.
VERBOSE_EVENT_TYPES = frozenset({"HEARTBEAT", "STALL_CHECK", "STALLED"})

# Routine ticks a viewer may hide. A heartbeat is always noise; a STALL_CHECK is
# noise only when it explicitly reports the session healthy, so a check that
# flags a stall, a fall-through, or any other signal is a real transition.
NOISE_EVENT_TYPES = frozenset({"HEARTBEAT", "STALL_CHECK"})


def is_noise_event(row: dict[str, Any]) -> bool:
    """True when an event is a routine tick that carries no real transition.

    Only a heartbeat or an explicitly healthy stall check is noise. A stall, a
    fall-through, an attempt, a fix-up, a review, or an error is never hidden,
    so filtering noise can never erase the signal a reviewer needs.
    """
    event_type = str(row.get("type") or "")
    if event_type == "HEARTBEAT":
        return True
    if event_type == "STALL_CHECK":
        payload = row.get("payload") or {}
        if payload.get("ok") is True or payload.get("stalled") is False:
            return True
        evidence = payload.get("evidence") or {}
        return str(evidence.get("status") or "").lower() == "ok"
    return False


def utc_now_iso() -> str:
    """UTC ISO 8601 timestamp for every persisted timestamp."""
    return datetime.now(UTC).isoformat(timespec="microseconds")


def epoch_to_iso(epoch_s: float) -> str:
    """UTC ISO 8601 for an epoch-seconds value."""
    return datetime.fromtimestamp(epoch_s, tz=UTC).isoformat(timespec="microseconds")


def iso_to_epoch(value: str | None) -> float | None:
    """Parse a persisted UTC ISO 8601 timestamp back to epoch seconds."""
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def new_id(prefix: str) -> str:
    """Opaque identifier with a readable prefix."""
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


class StoreError(RuntimeError):
    """Raised for store misuse, never swallowed by callers."""


def _migration_001(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE providers (
            id TEXT PRIMARY KEY,
            adapter TEXT NOT NULL,
            account_group TEXT,
            enabled INTEGER NOT NULL DEFAULT 1,
            privacy_class TEXT NOT NULL DEFAULT 'hosted',
            config_version INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL
        );
        CREATE TABLE provider_accounts (
            id TEXT PRIMARY KEY,
            provider_id TEXT NOT NULL REFERENCES providers(id),
            credential_ref TEXT NOT NULL,
            credential_hash TEXT,
            label TEXT,
            org TEXT,
            active INTEGER NOT NULL DEFAULT 1,
            auth_source TEXT,
            config_version INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL
        );
        CREATE TABLE provider_status (
            id TEXT PRIMARY KEY,
            account_id TEXT NOT NULL REFERENCES provider_accounts(id),
            observed_at TEXT NOT NULL,
            source TEXT NOT NULL,
            remaining_json TEXT,
            reset_at TEXT,
            raw_sanitized_json TEXT
        );
        CREATE TABLE models (
            id TEXT PRIMARY KEY,
            family TEXT,
            snapshot TEXT,
            modalities_json TEXT,
            context_tokens INTEGER,
            output_tokens INTEGER,
            provenance_json TEXT,
            created_at TEXT NOT NULL
        );
        CREATE TABLE routes (
            id TEXT PRIMARY KEY,
            provider_id TEXT NOT NULL REFERENCES providers(id),
            model_id TEXT NOT NULL REFERENCES models(id),
            native_id TEXT NOT NULL,
            display_name TEXT,
            access_type TEXT NOT NULL DEFAULT 'api',
            free INTEGER NOT NULL DEFAULT 1,
            price_in_microusd INTEGER,
            price_out_microusd INTEGER,
            price_observed_at TEXT,
            quota_group TEXT,
            concurrency_group TEXT,
            privacy_class TEXT NOT NULL DEFAULT 'hosted',
            context_tokens INTEGER,
            context_provenance TEXT NOT NULL DEFAULT 'unknown',
            tool_support INTEGER NOT NULL DEFAULT 1,
            vision INTEGER NOT NULL DEFAULT 0,
            modalities_json TEXT,
            enabled INTEGER NOT NULL DEFAULT 1,
            deny_reason TEXT,
            tombstoned INTEGER NOT NULL DEFAULT 0,
            first_seen_at TEXT NOT NULL,
            last_seen_at TEXT NOT NULL
        );
        CREATE UNIQUE INDEX routes_native ON routes(provider_id, native_id);
        """
    )


def _migration_002(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE probes (
            id TEXT PRIMARY KEY,
            route_id TEXT NOT NULL REFERENCES routes(id),
            tier TEXT NOT NULL,
            started_at TEXT NOT NULL,
            latency_ms INTEGER,
            state TEXT NOT NULL,
            error_code TEXT,
            sanitized_error TEXT,
            reset_at TEXT,
            request_class TEXT NOT NULL DEFAULT 'one_line_text',
            probe_version INTEGER NOT NULL,
            credential_id TEXT,
            org TEXT
        );
        CREATE INDEX probes_route_time ON probes(route_id, started_at DESC);
        CREATE TABLE provider_limits (
            group_id TEXT PRIMARY KEY,
            limit_value INTEGER NOT NULL,
            learned_at TEXT NOT NULL,
            evidence_probe_id TEXT,
            recovery_state TEXT
        );
        CREATE TABLE observations (
            id TEXT PRIMARY KEY,
            model_id TEXT NOT NULL REFERENCES models(id),
            kind TEXT,
            source_type TEXT NOT NULL,
            source_id TEXT,
            source_date TEXT,
            raw_value REAL,
            normalized_score REAL,
            sample_size INTEGER,
            grader_version TEXT,
            metadata_json TEXT,
            created_at TEXT NOT NULL
        );
        CREATE TABLE scores (
            model_id TEXT NOT NULL,
            kind TEXT NOT NULL,
            score REAL NOT NULL,
            confidence REAL NOT NULL,
            source_count INTEGER NOT NULL,
            scoring_version INTEGER NOT NULL,
            computed_at TEXT NOT NULL,
            PRIMARY KEY (model_id, kind, scoring_version)
        );
        CREATE TABLE selections (
            id TEXT PRIMARY KEY,
            request_metadata_json TEXT NOT NULL,
            policy_version INTEGER NOT NULL,
            scoring_version INTEGER NOT NULL,
            ranked_json TEXT,
            excluded_json TEXT,
            free_certificate_id TEXT,
            created_at TEXT NOT NULL
        );
        """
    )


def _migration_003(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE jobs (
            id TEXT PRIMARY KEY,
            repo_id TEXT,
            worktree TEXT,
            branch TEXT,
            branch_generation INTEGER NOT NULL DEFAULT 1,
            base_sha TEXT,
            privacy TEXT NOT NULL DEFAULT 'private',
            kind TEXT,
            priority INTEGER NOT NULL DEFAULT 3,
            lane INTEGER,
            focus_rank INTEGER,
            state TEXT NOT NULL DEFAULT 'requested',
            brief_path TEXT,
            brief_sha TEXT,
            requested_by TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE attempts (
            id TEXT PRIMARY KEY,
            job_id TEXT NOT NULL REFERENCES jobs(id),
            selection_id TEXT,
            route_id TEXT,
            account_id TEXT,
            org TEXT,
            attempt_number INTEGER NOT NULL,
            transport_retry INTEGER NOT NULL DEFAULT 0,
            stall_restart INTEGER NOT NULL DEFAULT 0,
            session_id TEXT,
            process_group TEXT,
            fencing_token TEXT,
            started_at TEXT NOT NULL,
            ended_at TEXT,
            exit_code INTEGER,
            error_class TEXT,
            result_class TEXT,
            cost_microusd INTEGER
        );
        CREATE TABLE sessions (
            id TEXT PRIMARY KEY,
            attempt_id TEXT REFERENCES attempts(id),
            harness TEXT NOT NULL,
            harness_session_id TEXT NOT NULL,
            directory TEXT NOT NULL,
            last_progress_at TEXT,
            progress_fingerprint TEXT,
            state TEXT NOT NULL DEFAULT 'active',
            deleted_at TEXT,
            UNIQUE (harness, harness_session_id)
        );
        CREATE TABLE job_events (
            job_id TEXT NOT NULL REFERENCES jobs(id),
            sequence INTEGER NOT NULL,
            type TEXT NOT NULL,
            payload_json TEXT,
            created_at TEXT NOT NULL,
            dedupe_key TEXT UNIQUE,
            PRIMARY KEY (job_id, sequence)
        );
        CREATE TABLE reviews (
            job_id TEXT NOT NULL REFERENCES jobs(id),
            round INTEGER NOT NULL,
            diff_sha TEXT,
            reviewer_route_id TEXT,
            findings_path TEXT,
            ci_evidence_json TEXT,
            decision TEXT,
            created_at TEXT NOT NULL,
            PRIMARY KEY (job_id, round)
        );
        CREATE TABLE approvals (
            id TEXT PRIMARY KEY,
            job_id TEXT NOT NULL REFERENCES jobs(id),
            kind TEXT NOT NULL,
            bound_sha TEXT,
            route_id TEXT,
            max_cost_microusd INTEGER,
            expires_at TEXT,
            used_at TEXT
        );
        CREATE TABLE leases (
            resource_id TEXT PRIMARY KEY,
            owner_id TEXT NOT NULL,
            fencing_token TEXT NOT NULL,
            expires_at TEXT,
            heartbeat_at TEXT
        );
        """
    )


def _migration_004(conn: sqlite3.Connection) -> None:
    # supervisor package identity per job (section 9.1): an immutable package
    # version and content hash recorded in each job row.
    conn.executescript(
        """
        ALTER TABLE jobs ADD COLUMN supervisor_version TEXT;
        ALTER TABLE jobs ADD COLUMN supervisor_hash TEXT;
        """
    )


def _migration_005(conn: sqlite3.Connection) -> None:
    # The model a job asked for by name, so a run resumed after a restart asks
    # for it again instead of falling back to the general ranking.
    conn.executescript("ALTER TABLE jobs ADD COLUMN requested_model TEXT;")


def _migration_006(conn: sqlite3.Connection) -> None:
    # Caller constraints a submitted job must carry across a restart, so a
    # resumed run asks for the same context, vision, scope, and fix size; and a
    # durable log for session-cleanup sweeps that are not tied to one job.
    conn.executescript(
        """
        ALTER TABLE jobs ADD COLUMN min_context INTEGER;
        ALTER TABLE jobs ADD COLUMN needs_vision INTEGER NOT NULL DEFAULT 0;
        ALTER TABLE jobs ADD COLUMN small_fix INTEGER NOT NULL DEFAULT 0;
        ALTER TABLE jobs ADD COLUMN owner_scope TEXT;
        CREATE TABLE sweep_log (
            id TEXT PRIMARY KEY,
            job_id TEXT REFERENCES jobs(id),
            deleted_json TEXT,
            kept_json TEXT,
            skipped_user INTEGER NOT NULL DEFAULT 0,
            dry_run INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL
        );
        """
    )


def _migration_007(conn: sqlite3.Connection) -> None:
    # The harness a job runs on: OpenCode remains the default, PI is the
    # second first-class harness. Every existing row keeps 'opencode'.
    conn.executescript(
        "ALTER TABLE jobs ADD COLUMN harness TEXT NOT NULL DEFAULT 'opencode';"
    )


def _migration_008(conn: sqlite3.Connection) -> None:
    # Route health tracking: persist cooldown, failure counts, latency, outcomes
    # per route/model/provider/account for data-driven routing decisions.
    conn.executescript(
        """
        CREATE TABLE route_health (
            id TEXT PRIMARY KEY,
            route_id TEXT NOT NULL REFERENCES routes(id),
            model_id TEXT NOT NULL REFERENCES models(id),
            provider_id TEXT NOT NULL REFERENCES providers(id),
            account_id TEXT REFERENCES provider_accounts(id),
            failure_count INTEGER NOT NULL DEFAULT 0,
            success_count INTEGER NOT NULL DEFAULT 0,
            last_failure_class TEXT,
            last_failure_at TEXT,
            last_success_at TEXT,
            cooldown_until TEXT,
            total_latency_ms INTEGER NOT NULL DEFAULT 0,
            total_tokens INTEGER NOT NULL DEFAULT 0,
            avg_tps REAL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE INDEX route_health_route ON route_health(route_id);
        CREATE INDEX route_health_model ON route_health(model_id);
        CREATE INDEX route_health_provider ON route_health(provider_id);
        CREATE INDEX route_health_account ON route_health(account_id);
        CREATE INDEX route_health_cooldown ON route_health(cooldown_until);
        """
    )


_MIGRATIONS: Sequence = (
    _migration_001,
    _migration_002,
    _migration_003,
    _migration_004,
    _migration_005,
    _migration_006,
    _migration_007,
    _migration_008,
)


class Store:
    """Thread-safe SQLite wrapper with versioned migrations and transactions."""

    def __init__(self, path: str | os.PathLike[str] | None = None) -> None:
        self.path = Path(path or os.environ.get("CURATOR_DB") or DEFAULT_DB_PATH)
        self._local = threading.local()
        self.migrate()

    # ------------------------------------------------------------- connections
    @property
    def conn(self) -> sqlite3.Connection:
        """One connection per thread, opened lazily."""
        conn = getattr(self._local, "conn", None)
        if conn is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(self.path), timeout=30.0, isolation_level=None)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA foreign_keys=ON")
            conn.execute("PRAGMA busy_timeout=30000")
            self._local.conn = conn
        return conn

    def close(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            conn.close()
            self._local.conn = None

    def __enter__(self) -> Store:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ------------------------------------------------------------- migrations
    def migrate(self) -> int:
        """Apply every pending migration; returns the resulting schema version."""
        conn = self.conn
        version = int(conn.execute("PRAGMA user_version").fetchone()[0])
        for index, migration in enumerate(_MIGRATIONS, start=1):
            if version >= index:
                continue
            # ``executescript`` commits any pending transaction itself, so a
            # migration runs on its own and sets its version when it succeeds.
            migration(conn)
            conn.execute(f"PRAGMA user_version={index}")
            version = index
        return version

    @property
    def schema_version(self) -> int:
        return int(self.conn.execute("PRAGMA user_version").fetchone()[0])

    # ------------------------------------------------------------- transactions
    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Run a block in one transaction, rolling back on any exception."""
        conn = self.conn
        conn.execute("BEGIN IMMEDIATE")
        try:
            yield conn
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        conn.execute("COMMIT")

    # ------------------------------------------------------------- primitives
    def execute(self, sql: str, params: Iterable[Any] = ()) -> sqlite3.Cursor:
        return self.conn.execute(sql, tuple(params))

    def executemany(self, sql: str, seq: Iterable[Sequence[Any]]) -> sqlite3.Cursor:
        return self.conn.executemany(sql, [tuple(row) for row in seq])

    def fetchall(self, sql: str, params: Iterable[Any] = ()) -> list[dict[str, Any]]:
        return [dict(row) for row in self.conn.execute(sql, tuple(params)).fetchall()]

    def fetchone(self, sql: str, params: Iterable[Any] = ()) -> dict[str, Any] | None:
        row = self.conn.execute(sql, tuple(params)).fetchone()
        return dict(row) if row is not None else None

    # ------------------------------------------------------------- events
    def append_event(
        self,
        job_id: str,
        event_type: str,
        payload: dict[str, Any] | None = None,
        dedupe_key: str | None = None,
        now: str | None = None,
    ) -> dict[str, Any]:
        """Append one job event with a monotonic sequence and optional dedupe key.

        A repeated ``dedupe_key`` is a no-op: deduplicated events such as
        ``IDLE15m`` or ``HEARTBEAT`` must never double-report a transition.
        """
        stamp = now or utc_now_iso()
        payload_json = json.dumps(payload or {}, sort_keys=True)
        with self.transaction() as conn:
            if dedupe_key is not None:
                existing = conn.execute(
                    "SELECT job_id, sequence, type, payload_json, created_at FROM job_events WHERE dedupe_key=?",
                    (dedupe_key,),
                ).fetchone()
                if existing is not None:
                    return dict(existing)
            row = conn.execute(
                "SELECT COALESCE(MAX(sequence), 0) + 1 AS next FROM job_events WHERE job_id=?",
                (job_id,),
            ).fetchone()
            conn.execute(
                "INSERT INTO job_events (job_id, sequence, type, payload_json, created_at, dedupe_key)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (job_id, row["next"], event_type, payload_json, stamp, dedupe_key),
            )
        return {
            "job_id": job_id,
            "sequence": row["next"],
            "type": event_type,
            "payload_json": payload_json,
            "created_at": stamp,
        }

    def events(self, job_id: str, after_sequence: int = 0) -> list[dict[str, Any]]:
        rows = self.fetchall(
            "SELECT sequence, type, payload_json, created_at, dedupe_key FROM job_events"
            " WHERE job_id=? AND sequence>? ORDER BY sequence",
            (job_id, after_sequence),
        )
        for row in rows:
            row["payload"] = json.loads(row.pop("payload_json") or "{}")
        return rows

    def event_window(
        self,
        job_id: str,
        after_sequence: int = 0,
        *,
        limit: int | None = None,
        hide_heartbeats: bool = False,
    ) -> dict[str, Any]:
        """A window of a job's events with noise filtering and page metadata.

        Returns ``{events, count, next_after, total_events, omitted_heartbeats}``.
        ``hide_heartbeats`` drops routine ticks (see :func:`is_noise_event`) while
        every real transition stays. ``next_after`` is the ``after`` value for the
        next request: the last returned sequence when a ``limit`` truncated the
        window, otherwise the newest sequence in the window so an incremental
        poll never re-reads events it has already seen.
        """
        rows = self.events(job_id, after_sequence)
        total_events = len(rows)
        if hide_heartbeats:
            kept = [row for row in rows if not is_noise_event(row)]
            omitted = len(rows) - len(kept)
        else:
            kept = rows
            omitted = 0
        truncated = limit is not None and len(kept) > limit
        events = kept[:limit] if truncated else kept
        if truncated:
            next_after = events[-1]["sequence"] if events else after_sequence
        else:
            next_after = rows[-1]["sequence"] if rows else after_sequence
        return {
            "events": events,
            "count": len(events),
            "next_after": next_after,
            "total_events": total_events,
            "omitted_heartbeats": omitted,
        }

    # --------------------------------------------------------------- jobs
    def job(self, job_id: str) -> dict[str, Any] | None:
        return self.fetchone("SELECT * FROM jobs WHERE id=?", (job_id,))

    # ------------------------------------------------------------- retention
    def retention_sweep(self, now_epoch: float | None = None) -> dict[str, int]:
        """Bounded housekeeping that never deletes a current data point.

        Probes older than the probe retention, verbose events older than the
        verbose retention, and finished job metadata older than the job
        retention are removed. Observations and scores are never swept here.
        """
        import time as _time

        now = now_epoch if now_epoch is not None else _time.time()

        def cutoff(days: int) -> str:
            return epoch_to_iso(now - days * 86400)

        with self.transaction() as conn:
            # A finished job's children go first: foreign keys are on, so a
            # parent delete would fail while attempts or events still name it.
            finished = [
                row["id"]
                for row in conn.execute(
                    "SELECT id FROM jobs WHERE state IN ('done','failed','cancelled','rejected')"
                    " AND updated_at < ?",
                    (cutoff(JOB_METADATA_RETENTION_DAYS),),
                ).fetchall()
            ]
            for job_id in finished:
                # Reviews and approvals reference the job too: foreign keys are
                # on, so they go before the parent or every sweep fails.
                conn.execute("DELETE FROM job_events WHERE job_id=?", (job_id,))
                conn.execute("DELETE FROM reviews WHERE job_id=?", (job_id,))
                conn.execute("DELETE FROM approvals WHERE job_id=?", (job_id,))
                conn.execute(
                    "DELETE FROM sessions WHERE attempt_id IN (SELECT id FROM attempts WHERE job_id=?)",
                    (job_id,),
                )
                conn.execute("DELETE FROM attempts WHERE job_id=?", (job_id,))
                conn.execute("DELETE FROM jobs WHERE id=?", (job_id,))
            probes = conn.execute(
                "DELETE FROM probes WHERE started_at < ? AND id NOT IN ("
                "  SELECT p.id FROM probes p JOIN provider_limits l ON l.evidence_probe_id=p.id"
                ")",
                (cutoff(PROBE_RETENTION_DAYS),),
            ).rowcount
            events = conn.execute(
                "DELETE FROM job_events WHERE created_at < ? AND type IN ({})".format(
                    ",".join("?" * len(VERBOSE_EVENT_TYPES))
                ),
                (cutoff(VERBOSE_EVENT_RETENTION_DAYS), *sorted(VERBOSE_EVENT_TYPES)),
            ).rowcount
        return {"probes": probes, "verbose_events": events, "finished_jobs": len(finished)}


def env_flag(name: str, default: bool = False) -> bool:
    """Boolean environment flag used by the CLI and the paid guard rails."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


# Route health methods
def get_route_health(store: Store, route_id: str) -> dict[str, Any] | None:
    """Get route health record for a route."""
    return store.fetchone(
        "SELECT * FROM route_health WHERE route_id=?", (route_id,)
    )


def get_model_health(store: Store, model_id: str) -> list[dict[str, Any]]:
    """Get all route health records for a model."""
    return store.fetchall(
        "SELECT * FROM route_health WHERE model_id=?", (model_id,)
    )


def get_provider_health(store: Store, provider_id: str) -> list[dict[str, Any]]:
    """Get all route health records for a provider."""
    return store.fetchall(
        "SELECT * FROM route_health WHERE provider_id=?", (provider_id,)
    )


def get_account_health(store: Store, account_id: str) -> list[dict[str, Any]]:
    """Get all route health records for an account."""
    return store.fetchall(
        "SELECT * FROM route_health WHERE account_id=?", (account_id,)
    )


def record_route_failure(
    store: Store,
    route_id: str,
    model_id: str,
    provider_id: str,
    account_id: str | None,
    error_class: str,
    now_epoch: float | None = None,
) -> None:
    """Record a route failure and update cooldown.

    Failure classes in curator.router.ROUTE_COOLDOWN_STATES set cooldown_until
    to now + ROUTE_COOLDOWN_S. Other failure classes (for example caller_error)
    do not start a cooldown and must not erase an existing one either.
    """
    import time as _time

    from curator.router import ROUTE_COOLDOWN_S, ROUTE_COOLDOWN_STATES

    now = now_epoch if now_epoch is not None else _time.time()
    now_iso = epoch_to_iso(now)

    # Get or create route health record
    existing = store.fetchone("SELECT * FROM route_health WHERE route_id=?", (route_id,))
    if existing:
        failure_count = existing["failure_count"] + 1
        if error_class in ROUTE_COOLDOWN_STATES:
            cooldown_until = epoch_to_iso(now + ROUTE_COOLDOWN_S)
        else:
            # Non-cooldown failure: keep any existing cooldown untouched.
            cooldown_until = existing["cooldown_until"]
        store.execute(
            """UPDATE route_health SET
               failure_count=?, last_failure_class=?, last_failure_at=?,
               cooldown_until=?, updated_at=?
               WHERE route_id=?""",
            (failure_count, error_class, now_iso, cooldown_until, now_iso, route_id),
        )
    else:
        # Create new record - use passed model_id, provider_id, account_id
        # (routes table has no account_id column; account_id comes from provider_accounts)
        cooldown_until = (
            epoch_to_iso(now + ROUTE_COOLDOWN_S)
            if error_class in ROUTE_COOLDOWN_STATES
            else None
        )
        store.execute(
            """INSERT INTO route_health (id, route_id, model_id, provider_id, account_id,
               failure_count, success_count, last_failure_class, last_failure_at,
               cooldown_until, created_at, updated_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (new_id("rh"), route_id, model_id, provider_id, account_id,
             1, 0, error_class, now_iso, cooldown_until, now_iso, now_iso),
        )


def record_route_success(
    store: Store,
    route_id: str,
    model_id: str,
    provider_id: str,
    account_id: str | None,
    latency_ms: int | None = None,
    tokens: int | None = None,
    now_epoch: float | None = None,
) -> None:
    """Record a route success and clear any stale cooldown."""
    import time as _time

    now = now_epoch if now_epoch is not None else _time.time()
    now_iso = epoch_to_iso(now)

    existing = store.fetchone("SELECT * FROM route_health WHERE route_id=?", (route_id,))
    if existing:
        success_count = existing["success_count"] + 1
        total_latency = (existing["total_latency_ms"] or 0) + (latency_ms or 0)
        total_tokens = (existing["total_tokens"] or 0) + (tokens or 0)
        avg_tps = None
        if total_latency > 0 and total_tokens > 0:
            avg_tps = (total_tokens / (total_latency / 1000.0))
        # Clear cooldown on success
        store.execute(
            """UPDATE route_health SET
               success_count=?, last_success_at=?, total_latency_ms=?, total_tokens=?,
               avg_tps=?, cooldown_until=NULL, updated_at=?
               WHERE route_id=?""",
            (success_count, now_iso, total_latency, total_tokens, avg_tps, now_iso, route_id),
        )
    else:
        # Create new record - use passed model_id, provider_id, account_id
        total_latency = latency_ms or 0
        total_tokens = tokens or 0
        avg_tps = None
        if total_latency > 0 and total_tokens > 0:
            avg_tps = (total_tokens / (total_latency / 1000.0))
        store.execute(
            """INSERT INTO route_health (id, route_id, model_id, provider_id, account_id,
               failure_count, success_count, last_success_at, total_latency_ms,
               total_tokens, avg_tps, created_at, updated_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (new_id("rh"), route_id, model_id, provider_id, account_id,
             0, 1, now_iso, total_latency, total_tokens, avg_tps, now_iso, now_iso),
        )


def is_route_cooling(store: Store, route_id: str, now_epoch: float | None = None) -> bool:
    """Check if a route is in cooldown."""
    import time as _time
    now = now_epoch if now_epoch is not None else _time.time()
    row = store.fetchone(
        "SELECT cooldown_until FROM route_health WHERE route_id=? AND cooldown_until IS NOT NULL",
        (route_id,),
    )
    if row and row["cooldown_until"]:
        try:
            cooldown_epoch = iso_to_epoch(row["cooldown_until"])
            return cooldown_epoch is not None and cooldown_epoch > now
        except Exception:
            return False
    return False


def get_cooling_routes(store: Store, now_epoch: float | None = None) -> list[str]:
    """Get all route IDs that are currently cooling down."""
    import time as _time
    now = now_epoch if now_epoch is not None else _time.time()
    now_iso = epoch_to_iso(now)
    rows = store.fetchall(
        "SELECT route_id FROM route_health WHERE cooldown_until > ?", (now_iso,)
    )
    return [row["route_id"] for row in rows]
