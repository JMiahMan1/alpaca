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

from .harnesses import REMINDER_HARNESSES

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


def _migration_009(conn: sqlite3.Connection) -> None:
    # Session notifications: scheduled reminders and durable job-event
    # subscriptions (the outbox). Reminders carry one delivery each; progress
    # digests are reminder rows with kind='digest' whose text merges until due.
    conn.executescript(
        """
        CREATE TABLE reminders (
            id TEXT PRIMARY KEY,
            kind TEXT NOT NULL DEFAULT 'reminder',
            harness TEXT NOT NULL,
            session_id TEXT NOT NULL,
            cwd TEXT,
            job_id TEXT,
            subscription_id TEXT,
            text TEXT NOT NULL,
            description TEXT NOT NULL DEFAULT 'Curator reminder',
            metadata_json TEXT NOT NULL DEFAULT '{}',
            delivery TEXT NOT NULL DEFAULT 'queue',
            resume INTEGER NOT NULL DEFAULT 1,
            due_at TEXT NOT NULL,
            repeat_s INTEGER,
            repeat_until TEXT,
            status TEXT NOT NULL DEFAULT 'pending',
            attempts INTEGER NOT NULL DEFAULT 0,
            last_error TEXT,
            next_attempt_at TEXT,
            idempotency_key TEXT UNIQUE,
            source TEXT NOT NULL DEFAULT 'api',
            created_by TEXT,
            expires_at TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            delivered_at TEXT
        );
        CREATE INDEX reminders_due ON reminders(status, due_at);
        CREATE INDEX reminders_session ON reminders(harness, session_id);
        CREATE INDEX reminders_job ON reminders(job_id);
        CREATE INDEX reminders_subscription ON reminders(subscription_id);
        CREATE TABLE job_subscriptions (
            id TEXT PRIMARY KEY,
            harness TEXT NOT NULL,
            session_id TEXT NOT NULL,
            cwd TEXT,
            label TEXT,
            job_id TEXT,
            events_json TEXT,
            delivery TEXT NOT NULL DEFAULT 'queue',
            urgent_delivery TEXT NOT NULL DEFAULT 'steer',
            resume INTEGER NOT NULL DEFAULT 1,
            digest_interval_s INTEGER NOT NULL DEFAULT 600,
            status TEXT NOT NULL DEFAULT 'active',
            last_event_rowid INTEGER NOT NULL DEFAULT 0,
            last_digest_at TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE INDEX job_subscriptions_status ON job_subscriptions(status);
        CREATE INDEX job_subscriptions_session ON job_subscriptions(harness, session_id);
        CREATE INDEX job_subscriptions_job ON job_subscriptions(job_id);
        """
    )


def _migration_010(conn: sqlite3.Connection) -> None:
    # Durable per-event receipts so a progress digest is idempotent across a
    # crash between the digest mutation and the cursor advance. A receipt row
    # records that one event rowid was already folded into a subscription's
    # digest, so replaying the event after a cursor rewind is a no-op.
    conn.executescript(
        """
        CREATE TABLE subscription_event_receipts (
            subscription_id TEXT NOT NULL,
            job_id TEXT NOT NULL,
            event_rowid INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            PRIMARY KEY (subscription_id, job_id, event_rowid)
        );
        CREATE INDEX subscription_event_receipts_job ON subscription_event_receipts(job_id);
        """
    )


def _migration_011(conn: sqlite3.Connection) -> None:
    # Optional explicit title supplied at submission time. Historical jobs and
    # jobs whose brief carries a '# ' heading still resolve their title from
    # the brief; this column preserves a title when the brief_path cannot be
    # annotated (e.g. brief_path submissions).
    conn.executescript("ALTER TABLE jobs ADD COLUMN title TEXT;")


def _migration_012(conn: sqlite3.Connection) -> None:
    # Live pricing cache, model card metadata, and per-attempt token/cost capture.
    conn.executescript(
        """
        ALTER TABLE routes ADD COLUMN price_cache_read_microusd INTEGER;
        ALTER TABLE routes ADD COLUMN price_cache_write_microusd INTEGER;
        ALTER TABLE routes ADD COLUMN card_json TEXT;
        ALTER TABLE attempts ADD COLUMN tokens_in INTEGER;
        ALTER TABLE attempts ADD COLUMN tokens_out INTEGER;
        ALTER TABLE attempts ADD COLUMN tokens_reasoning INTEGER;
        ALTER TABLE attempts ADD COLUMN tokens_cache_read INTEGER;
        ALTER TABLE attempts ADD COLUMN tokens_cache_write INTEGER;
        ALTER TABLE attempts ADD COLUMN estimated_cost_microusd INTEGER;
        ALTER TABLE attempts ADD COLUMN estimated_cost_source TEXT;
        ALTER TABLE attempts ADD COLUMN estimated_rate_kind TEXT;
        """
    )


def _migration_013(conn: sqlite3.Connection) -> None:
    # Markdown task-file feeds so Curator can continuously work through a task
    # list in a .md file without duplicating items across ticks/restarts.
    conn.executescript(
        """
        CREATE TABLE task_files (
            id TEXT PRIMARY KEY,
            path TEXT NOT NULL,
            repo_root TEXT NOT NULL,
            worktree_prefix TEXT,
            privacy TEXT NOT NULL DEFAULT 'dev',
            kind TEXT NOT NULL DEFAULT 'backend_agentic',
            harness TEXT NOT NULL DEFAULT 'opencode',
            model TEXT,
            lane INTEGER NOT NULL DEFAULT 3,
            priority INTEGER NOT NULL DEFAULT 3,
            max_concurrent INTEGER NOT NULL DEFAULT 2,
            enabled INTEGER NOT NULL DEFAULT 1,
            last_tick_at TEXT,
            last_error TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE UNIQUE INDEX idx_task_files_path ON task_files(path);
        CREATE TABLE task_file_items (
            id TEXT PRIMARY KEY,
            task_file_id TEXT NOT NULL REFERENCES task_files(id) ON DELETE CASCADE,
            task_key TEXT NOT NULL,
            title TEXT NOT NULL,
            brief TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending',
            job_id TEXT REFERENCES jobs(id),
            worktree TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            UNIQUE(task_file_id, task_key)
        );
        """
    )


def _migration_014(conn: sqlite3.Connection) -> None:
    # Task-file items remember how often they were retried and why the last run
    # stopped. auto_completed marks completions the feeder itself recorded: only
    # those are revisited, so items an operator integrated by hand stay as set.
    conn.executescript(
        """
        ALTER TABLE task_file_items ADD COLUMN retries INTEGER NOT NULL DEFAULT 0;
        ALTER TABLE task_file_items ADD COLUMN last_reason TEXT;
        ALTER TABLE task_file_items ADD COLUMN auto_completed INTEGER NOT NULL DEFAULT 0;
        """
    )


def _migration_015(conn: sqlite3.Connection) -> None:
    # Add columns to provider_limits for capacity recovery tracking:
    # - max_capacity: configurable maximum per account (nvidia default 8)
    # - last_429_at: when the last 429 occurred (to delay recovery after rate limit)
    # - last_raise_at: when capacity was last raised (to enforce sustained success period)
    # - consecutive_success: count of consecutive successful acquisitions at full capacity
    conn.executescript(
        """
        ALTER TABLE provider_limits ADD COLUMN max_capacity INTEGER;
        ALTER TABLE provider_limits ADD COLUMN last_429_at TEXT;
        ALTER TABLE provider_limits ADD COLUMN last_raise_at TEXT;
        ALTER TABLE provider_limits ADD COLUMN consecutive_success INTEGER NOT NULL DEFAULT 0;
        """
    )


def _migration_016(conn: sqlite3.Connection) -> None:
    # Code review API: create review_comments in final shape, api_idempotency table,
    # and reviews.idempotency_key for verdict idempotency.
    conn.executescript(
        """
        CREATE TABLE review_comments (
            id TEXT PRIMARY KEY,
            job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
            author_kind TEXT NOT NULL DEFAULT 'person',
            file_path TEXT NOT NULL DEFAULT '',
            side TEXT NOT NULL DEFAULT 'new',
            line INTEGER NOT NULL DEFAULT 0,
            start_line INTEGER NOT NULL DEFAULT 0,
            end_line INTEGER NOT NULL DEFAULT 0,
            body TEXT NOT NULL DEFAULT '',
            author TEXT NOT NULL DEFAULT '',
            severity TEXT,
            head_sha TEXT NOT NULL DEFAULT '',
            outdated INTEGER NOT NULL DEFAULT 0,
            resolved INTEGER NOT NULL DEFAULT 0,
            suggestion TEXT,
            draft INTEGER NOT NULL DEFAULT 1,
            verdict_ref TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE INDEX review_comments_job ON review_comments(job_id);
        CREATE INDEX review_comments_verdict ON review_comments(verdict_ref);
        CREATE INDEX review_comments_head_sha ON review_comments(head_sha);
        CREATE INDEX review_comments_outdated ON review_comments(outdated);
        CREATE INDEX review_comments_resolved ON review_comments(resolved);

        ALTER TABLE reviews ADD COLUMN idempotency_key TEXT;
        CREATE INDEX reviews_idempotency ON reviews(job_id, idempotency_key);

        CREATE TABLE api_idempotency (
            scope TEXT NOT NULL,
            job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
            idempotency_key TEXT NOT NULL,
            response_json TEXT,
            created_at TEXT NOT NULL,
            PRIMARY KEY (scope, job_id, idempotency_key)
        );
        """
    )


def _migration_017(conn: sqlite3.Connection) -> None:
    # Free tier accounts (no billing, so a listed price is never charged), the
    # largest request a route takes, direct provider checks, and the day a free
    # tier route last asked for billing.
    conn.executescript(
        """
        ALTER TABLE routes ADD COLUMN free_tier INTEGER NOT NULL DEFAULT 0;
        ALTER TABLE routes ADD COLUMN max_request_tokens INTEGER;
        ALTER TABLE routes ADD COLUMN direct_probe_at TEXT;
        ALTER TABLE routes ADD COLUMN direct_probe_state TEXT;
        ALTER TABLE routes ADD COLUMN direct_probe_error TEXT;
        ALTER TABLE routes ADD COLUMN direct_probe_reset_at TEXT;
        ALTER TABLE routes ADD COLUMN direct_probe_consecutive_failures INTEGER NOT NULL DEFAULT 0;
        ALTER TABLE routes ADD COLUMN free_tier_paid_only_at TEXT;
        """
    )


def _migration_018(conn: sqlite3.Connection) -> None:
    # Maintenance mode: whether a drain is on, and the jobs it stopped.
    conn.executescript(
        """
        CREATE TABLE maintenance_state (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE maintenance_jobs (
            job_id TEXT PRIMARY KEY,
            worktree TEXT NOT NULL,
            branch TEXT NOT NULL,
            wip_commit_sha TEXT,
            session_id TEXT,
            state_at_drain TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        """
    )


def _migration_019(conn: sqlite3.Connection) -> None:
    # The small-database work: a marker column so the background shrink pass
    # (curator/shrink.py) finds only the rows it has not compacted yet, and
    # partial indexes that stay small because compacted rows leave the index.
    # New rows are written in the compact shape and marked at insert
    # (curator/compact.py), so the pass only ever rewrites the old rows.
    conn.executescript(
        """
        ALTER TABLE selections ADD COLUMN shrunk_at TEXT;
        ALTER TABLE job_events ADD COLUMN shrunk_at TEXT;
        CREATE INDEX selections_shrink_pending ON selections(shrunk_at, id) WHERE shrunk_at IS NULL;
        CREATE INDEX job_events_shrink_pending ON job_events(shrunk_at, type) WHERE shrunk_at IS NULL;
        """
    )


def _migration_020(conn: sqlite3.Connection) -> None:
    # Lessons from reviews (curator/lessons.py). The first five were learned by hand; as part of
    # the migration they are added once, and one that a person retires stays retired.
    conn.executescript(
        """
        CREATE TABLE lessons (
            id TEXT PRIMARY KEY,
            problem TEXT NOT NULL,
            advice TEXT NOT NULL,
            project TEXT NOT NULL DEFAULT '',
            state TEXT NOT NULL DEFAULT 'proposed',
            source TEXT NOT NULL,
            times_seen INTEGER NOT NULL DEFAULT 1,
            jobs_json TEXT NOT NULL DEFAULT '[]',
            rewritten_at TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE lesson_shows (
            lesson_id TEXT NOT NULL REFERENCES lessons(id) ON DELETE CASCADE,
            job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
            shown_at TEXT NOT NULL,
            came_back INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (lesson_id, job_id)
        );
        CREATE INDEX lesson_shows_job ON lesson_shows(job_id);
        CREATE TABLE lesson_notes (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        """
    )
    now = utc_now_iso()
    first = (
        ("", "New code passed its tests, but nothing in the running program called it.",
         "Add one test that starts the real program and reaches the new code the way a user does."),
        ("", "A migration that is already on main was changed or renumbered, which breaks the live database.",
         "Add a new migration at the end; never touch one that is on main."),
        ("", "A button looked fine in the test but an invisible layer covered it.",
         "In a browser test click the button itself, or check document.elementFromPoint at its centre."),
        ("", "In Playwright a later page.route rule wins, so a broad pattern swallowed a specific address.",
         "Register broad rules first and end address patterns with (\\?|$)."),
        ("sharedllm", "New Tailwind colour classes showed the wrong colour, because the theme file remaps named colours.",
         "After adding colour classes run scripts/gen-theme-css.mjs in services/ui and commit theme-remap.css."),
    )
    conn.executemany(
        "INSERT INTO lessons (id, project, problem, advice, state, source, created_at, updated_at)"
        " VALUES (?,?,?,?,'active','person',?,?)",
        [(f"les_first{number}", *item, now, now) for number, item in enumerate(first, start=1)],
    )


def _migration_021(conn: sqlite3.Connection) -> None:
    # Work done tally (docs/MODEL_CURATOR.md): commit and line stats saved on
    # the job when it finishes, so the numbers survive deletion of the
    # worktree; the shas that must not count (merges, commits that came in
    # from the main branch); and a plan-item heading given at submission.
    # Numbered 021, the next free number after main's last (020); the tally
    # itself is computed from jobs, job_events, attempts and reviews on every
    # read, so no aggregate table is stored. The notification switches for the
    # daily and weekly work summaries belong to the notices job, not this one.
    conn.executescript(
        """
        ALTER TABLE jobs ADD COLUMN commits_on_finish INTEGER;
        ALTER TABLE jobs ADD COLUMN lines_added_on_finish INTEGER;
        ALTER TABLE jobs ADD COLUMN lines_removed_on_finish INTEGER;
        ALTER TABLE jobs ADD COLUMN files_changed_on_finish INTEGER;
        ALTER TABLE jobs ADD COLUMN work_seconds_on_finish INTEGER;
        ALTER TABLE jobs ADD COLUMN work_excluded_shas_json TEXT;
        ALTER TABLE jobs ADD COLUMN work_stats_backfilled INTEGER NOT NULL DEFAULT 0;
        ALTER TABLE jobs ADD COLUMN plan_item TEXT;
        CREATE INDEX job_events_type_created ON job_events(type, created_at);
        CREATE INDEX attempts_started_at ON attempts(started_at);
        """
    )


def _migration_022(conn: sqlite3.Connection) -> None:
    # The work-done tally groups by project. The folder name is not the
    # project: "SharedLLM-tf-1" and "SharedLLM-mail-setup" are one project,
    # so the repository of the worktree is saved on the job at creation and
    # the tally reads it, which also works after the folder is gone.
    conn.executescript("ALTER TABLE jobs ADD COLUMN project TEXT;")


def _migration_023(conn: sqlite3.Connection) -> None:
    # check_results_json column on the jobs table (used by supervisor.verify_completion).
    import contextlib as _cl
    import sqlite3 as _sq
    with _cl.suppress(_sq.OperationalError):
        conn.execute("ALTER TABLE jobs ADD COLUMN check_results_json TEXT")
    # review_locks table (used by acquire_review_lock, release_review_lock, is_review_locked).
    with _cl.suppress(_sq.OperationalError):
        conn.execute(
            "CREATE TABLE IF NOT EXISTS review_locks "
            "(job_id TEXT PRIMARY KEY REFERENCES jobs(id), owner TEXT NOT NULL, acquired_at TEXT NOT NULL, expires_at TEXT NOT NULL)"
        )


def _migration_024(conn: sqlite3.Connection) -> None:
    # Waiting notes: persist per-job wait state for provider-group slot contention.
    # lane: the job's lane priority (lower = more urgent)
    # priority: the job's priority (lower = more urgent)
    conn.executescript(
        """
        CREATE TABLE waiting_notes (
            id TEXT PRIMARY KEY,
            job_id TEXT NOT NULL,
            group_id TEXT NOT NULL,
            lane INTEGER NOT NULL,
            priority INTEGER NOT NULL,
            waited_at TEXT NOT NULL,
            expired INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE INDEX waiting_notes_job ON waiting_notes(job_id);
        CREATE INDEX waiting_notes_group_expired ON waiting_notes(group_id, expired, lane, priority);
        """
    )


def _migration_025(conn: sqlite3.Connection) -> None:
    # Rejection tracking and job continuation linkage.
    # rejection_reason: the human-readable reason for rejection (never empty for new rejections)
    # rejection_by: 'person' or 'ai'
    # rejection_at: ISO timestamp when rejected
    # follow_up_job_id: the job that continued from this rejected job
    # continues_job_id: the rejected job this job continues from
    # work_kept_json: JSON with worktree, branch, head_sha, commits, uncommitted files
    conn.executescript(
        """
        ALTER TABLE jobs ADD COLUMN rejection_reason TEXT;
        ALTER TABLE jobs ADD COLUMN rejection_by TEXT;
        ALTER TABLE jobs ADD COLUMN rejection_at TEXT;
        ALTER TABLE jobs ADD COLUMN follow_up_job_id TEXT REFERENCES jobs(id);
        ALTER TABLE jobs ADD COLUMN continues_job_id TEXT REFERENCES jobs(id);
        ALTER TABLE jobs ADD COLUMN work_kept_json TEXT;
        """
    )


def _migration_026(conn: sqlite3.Connection) -> None:
    # Approved work on its way into the base branch (curator/landing.py). ``sha`` is the reviewed
    # commit, ``merged_sha`` that commit merged with the base, which is what CI checks and what lands.
    conn.executescript(
        """
        CREATE TABLE landings (
            job_id TEXT PRIMARY KEY REFERENCES jobs(id),
            sha TEXT NOT NULL,
            state TEXT NOT NULL,
            detail TEXT NOT NULL DEFAULT '',
            repo TEXT,
            base TEXT,
            base_sha TEXT,
            merged_sha TEXT,
            tries INTEGER NOT NULL DEFAULT 0,
            pushed_at REAL,
            looked_at REAL,
            queued_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE INDEX idx_landings_state ON landings(state);
        """
    )


def _migration_027(conn: sqlite3.Connection) -> None:
    """Add step and step_size columns to jobs table for step-split briefs."""
    conn.executescript(
        """
        ALTER TABLE jobs ADD COLUMN step INTEGER NOT NULL DEFAULT 1;
        ALTER TABLE jobs ADD COLUMN step_size INTEGER;
        """
    )


def _migration_028(conn: sqlite3.Connection) -> None:
    # Resumable findings index for step-split fixup briefs: JSON with the
    # total number of numbered findings and the number already handed over.
    conn.executescript("ALTER TABLE jobs ADD COLUMN findings_json TEXT;")


def _migration_029(conn: sqlite3.Connection) -> None:
    # What came of reading merged work once more (curator/look_back.py).
    conn.executescript(
        """
        CREATE TABLE look_backs (
            job_id TEXT PRIMARY KEY REFERENCES jobs(id),
            state TEXT NOT NULL,
            reviewer TEXT NOT NULL DEFAULT '',
            fault_json TEXT NOT NULL DEFAULT '',
            detail TEXT NOT NULL DEFAULT '',
            repair_job_id TEXT NOT NULL DEFAULT '',
            asked INTEGER NOT NULL DEFAULT 0,
            updated_at TEXT NOT NULL
        );
        """
    )


def _migration_030(conn: sqlite3.Connection) -> None:
    # Which merged work is live, and since which commit (curator/going_live.py).
    conn.executescript(
        """
        CREATE TABLE going_live (
            job_id TEXT PRIMARY KEY REFERENCES jobs(id),
            repo TEXT NOT NULL,
            sha TEXT NOT NULL,
            live_at TEXT NOT NULL
        );
        """
    )


def _migration_031(conn: sqlite3.Connection) -> None:
    # Add next_retry_at column to task_file_items so items with cooldowns
    # don't re-dispatch on the very next tick.
    conn.executescript(
        """
        ALTER TABLE task_file_items ADD COLUMN next_retry_at REAL;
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
    _migration_009,
    _migration_010,
    _migration_011,
    _migration_012,
    _migration_013,
    _migration_014,
    _migration_015,
    _migration_016,
    _migration_017,
    _migration_018,
    _migration_019,
    _migration_020,
    _migration_021,
    _migration_022,
    _migration_023,
    _migration_024,
    _migration_025,
    _migration_026,
    _migration_027,
    _migration_028,
    _migration_029,
    _migration_030,
    _migration_031,
)

# Reminder bounds enforced by the store; the HTTP layer validates first so a
# violation surfaces as a 422 instead of a 500.
MAX_REMINDER_TEXT_CHARS = 4000
MAX_REMINDER_METADATA_BYTES = 8192
REMINDER_DELIVERIES = ("steer", "queue", "follow_up")
REMINDER_KINDS = ("reminder", "digest")
REMINDER_SOURCES = ("api", "subscription", "manual")
SUBSCRIPTION_DELIVERIES = ("steer", "queue")
SUBSCRIPTION_STATUSES = ("active", "paused", "cancelled")
# A recurring reminder may not repeat faster than this (docs/MODEL_CURATOR.md).
MIN_REPEAT_S = 30
MAX_REPEAT_S = 60 * 60 * 24


def _decode_reminder(row: dict[str, Any] | None) -> dict[str, Any] | None:
    """A reminder row with its metadata parsed; None stays None."""
    if row is None:
        return None
    out = dict(row)
    out["metadata"] = json.loads(out.pop("metadata_json") or "{}")
    return out


def _decode_subscription(row: dict[str, Any] | None) -> dict[str, Any] | None:
    """A subscription row with its event list parsed; None stays None."""
    if row is None:
        return None
    out = dict(row)
    events_json = out.pop("events_json", None)
    out["events"] = json.loads(events_json) if events_json else None
    return out


def bounded_digest_text(header: str, body: Sequence[str], new_line: str) -> str:
    """Build a bounded digest text: header plus the newest lines, oldest first dropped.

    The header (first line) is always kept verbatim. The existing ``body`` lines
    and the incoming ``new_line`` are kept newest-first: the oldest body lines
    are dropped first until the joined text fits within
    :data:`MAX_REMINDER_TEXT_CHARS`. The newest line is never left as a partial
    truncation in the middle of the text. If ``new_line`` alone exceeds the
    remaining budget after the header, it is truncated with a trailing ellipsis
    (``...``) so it stays present and readable. The result never exceeds the
    bound, and the header is never truncated unless it alone exceeds it.
    """
    limit = MAX_REMINDER_TEXT_CHARS
    lines = [header, *body, new_line]
    # Fast path: everything fits within the bound.
    if sum(len(item) + 1 for item in lines) - 1 <= limit:
        return "\n".join(lines)
    # Drop the oldest body lines (never the header or the newest line) until it
    # fits. This keeps the newest progress and discards the stalest first.
    kept_body = list(body)
    while kept_body:
        candidate = [header, *kept_body, new_line]
        if sum(len(item) + 1 for item in candidate) - 1 <= limit:
            return "\n".join(candidate)
        kept_body = kept_body[1:]
    # Only the header and the newest line remain and they still do not fit: the
    # newest line is longer than the budget, so truncate it with an ellipsis.
    keep = limit - len(header) - 1 - 3
    if keep <= 0:
        # Defensive: the header alone consumes the whole budget.
        return header[:limit]
    return header + "\n" + new_line[:keep] + "..."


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

    # ------------------------------------------------------------ size stats
    def database_size(self) -> dict[str, int]:
        """The file's size and what a rebuild would give back; instant, for /health."""
        free_pages = int(self.conn.execute("PRAGMA freelist_count").fetchone()[0])
        page_size = int(self.conn.execute("PRAGMA page_size").fetchone()[0])
        size = self.path.stat().st_size if self.path.exists() else 0
        return {"size_bytes": size, "reclaimable_bytes": free_pages * page_size}

    def database_stats(self) -> dict[str, Any]:
        """The size of the database file and its largest tables, for /api/database.

        ``size_bytes`` is the main database file on disk (the WAL is separate
        and transient). ``largest_tables`` comes from the ``dbstat`` virtual
        table; a SQLite build without it reports an empty list rather than
        guessing, and the health answer says so.
        """
        size = self.path.stat().st_size if self.path.exists() else 0
        tables: list[dict[str, Any]] = []
        unavailable = False
        try:
            rows = self.fetchall(
                "SELECT name, SUM(pgsize) AS bytes FROM dbstat GROUP BY name ORDER BY bytes DESC LIMIT 5"
            )
            tables = [{"table": str(row["name"]), "bytes": int(row["bytes"] or 0)} for row in rows]
        except sqlite3.Error:
            unavailable = True
        stats: dict[str, Any] = {"size_bytes": size, "largest_tables": tables}
        if unavailable:
            stats["largest_tables_error"] = "dbstat unavailable in this SQLite build"
        return stats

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
            # Every new event is written in its current (compact) shape and
            # marked at insert, so the background shrink pass only ever
            # rewrites the old rows that predate this marker (migration 019).
            conn.execute(
                "INSERT INTO job_events (job_id, sequence, type, payload_json, created_at, dedupe_key, shrunk_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (job_id, row["next"], event_type, payload_json, stamp, dedupe_key, stamp),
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

    # -------------------------------------------------------- notifications
    def create_reminder(
        self,
        *,
        harness: str,
        session_id: str,
        text: str,
        due_at: str,
        cwd: str | None = None,
        job_id: str | None = None,
        subscription_id: str | None = None,
        description: str = "Curator reminder",
        metadata: dict[str, Any] | None = None,
        delivery: str = "queue",
        resume: bool = True,
        repeat_s: int | None = None,
        repeat_until: str | None = None,
        idempotency_key: str | None = None,
        source: str = "api",
        created_by: str | None = None,
        expires_at: str | None = None,
        kind: str = "reminder",
        now: str | None = None,
    ) -> tuple[dict[str, Any], bool]:
        """Insert one reminder; returns ``(row, created)``.

        A repeated ``idempotency_key`` is a no-op returning the existing row
        with ``created=False``: a retried POST must never double-schedule.
        Bounds and enumerations are enforced here so every writer (HTTP, CLI,
        notifier) gets the same guarantee.

        ``cwd`` is optional informational metadata for OpenCode delivery:
        reminders can be created without it, and a stale, moved, or absent
        cwd is accepted as-is. Delivery is keyed by session id; the harness
        resolves a stable existing runtime directory at send time.
        """
        if harness not in REMINDER_HARNESSES:
            raise StoreError(f"harness must be one of: {', '.join(REMINDER_HARNESSES)}")
        if not str(session_id or "").strip():
            raise StoreError("session_id is required")
        if kind not in REMINDER_KINDS:
            raise StoreError(f"kind must be one of: {', '.join(REMINDER_KINDS)}")
        if delivery not in REMINDER_DELIVERIES:
            raise StoreError(f"delivery must be one of: {', '.join(REMINDER_DELIVERIES)}")
        if source not in REMINDER_SOURCES:
            raise StoreError(f"source must be one of: {', '.join(REMINDER_SOURCES)}")
        # Mirror the HTTP bounds so every writer (HTTP, CLI, notifier) gets the
        # same guarantee. The HTTP layer validates first, so a valid request is
        # never rejected here.
        if repeat_s is not None and (
            isinstance(repeat_s, bool)
            or not isinstance(repeat_s, int)
            or not MIN_REPEAT_S <= repeat_s <= MAX_REPEAT_S
        ):
            raise StoreError(
                f"repeat_s must be an integer from {MIN_REPEAT_S} to {MAX_REPEAT_S}"
            )
        if repeat_until is not None:
            due_epoch = iso_to_epoch(due_at)
            until_epoch = iso_to_epoch(repeat_until)
            if (
                due_epoch is not None
                and until_epoch is not None
                and until_epoch <= due_epoch
            ):
                raise StoreError("repeat_until must be after due_at")
        if not str(text or "").strip():
            raise StoreError("text is required")
        if len(text) > MAX_REMINDER_TEXT_CHARS:
            raise StoreError(f"text is bounded to {MAX_REMINDER_TEXT_CHARS} characters")
        meta = metadata if metadata is not None else {}
        if not isinstance(meta, dict):
            raise StoreError("metadata must be an object")
        meta_json = json.dumps(meta, sort_keys=True)
        if len(meta_json.encode("utf-8")) > MAX_REMINDER_METADATA_BYTES:
            raise StoreError(f"metadata is bounded to {MAX_REMINDER_METADATA_BYTES} bytes")
        stamp = now or utc_now_iso()
        reminder_id = new_id("rem")
        if idempotency_key is not None:
            existing = self.find_reminder_by_idempotency_key(idempotency_key)
            if existing is not None:
                return existing, False
        try:
            self.execute(
                "INSERT INTO reminders (id, kind, harness, session_id, cwd, job_id, subscription_id,"
                " text, description, metadata_json, delivery, resume, due_at, repeat_s, repeat_until,"
                " status, attempts, idempotency_key, source, created_by, expires_at, created_at, updated_at)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,'pending',0,?,?,?,?,?,?)",
                (
                    reminder_id, kind, harness, session_id, cwd, job_id, subscription_id, text,
                    description, meta_json, delivery, int(bool(resume)), due_at, repeat_s,
                    repeat_until, idempotency_key, source, created_by, expires_at, stamp, stamp,
                ),
            )
        except sqlite3.IntegrityError:
            # A concurrent writer won the idempotency race: return its row.
            existing = (
                self.find_reminder_by_idempotency_key(idempotency_key)
                if idempotency_key is not None
                else None
            )
            if existing is not None:
                return existing, False
            raise
        row = self.get_reminder(reminder_id)
        assert row is not None  # just inserted on this connection
        return row, True

    def get_reminder(self, reminder_id: str) -> dict[str, Any] | None:
        return _decode_reminder(self.fetchone("SELECT * FROM reminders WHERE id=?", (reminder_id,)))

    def find_reminder_by_idempotency_key(self, idempotency_key: str) -> dict[str, Any] | None:
        return _decode_reminder(
            self.fetchone("SELECT * FROM reminders WHERE idempotency_key=?", (idempotency_key,))
        )

    def list_reminders(
        self,
        *,
        status: str | None = None,
        harness: str | None = None,
        session_id: str | None = None,
        job_id: str | None = None,
        subscription_id: str | None = None,
        kind: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Reminders matching every given filter, newest first."""
        sql = "SELECT * FROM reminders WHERE 1=1"
        params: list[Any] = []
        for column, value in (
            ("status", status),
            ("harness", harness),
            ("session_id", session_id),
            ("job_id", job_id),
            ("subscription_id", subscription_id),
            ("kind", kind),
        ):
            if value is not None:
                sql += f" AND {column}=?"
                params.append(value)
        sql += " ORDER BY created_at DESC, rowid DESC LIMIT ?"
        params.append(int(limit))
        return [_decode_reminder(row) for row in self.fetchall(sql, params)]

    def cancel_reminder(self, reminder_id: str) -> dict[str, Any] | None:
        """Cancel a pending, queued, or failed reminder; idempotent.

        Returns None when the reminder does not exist or is delivering or
        delivered: a message in flight or already delivered cannot be unsent.
        """
        with self.transaction() as conn:
            row = conn.execute("SELECT * FROM reminders WHERE id=?", (reminder_id,)).fetchone()
            if row is None:
                return None
            row = dict(row)
            if row["status"] in ("delivering", "delivered"):
                return None
            if row["status"] != "cancelled":
                conn.execute(
                    "UPDATE reminders SET status='cancelled', updated_at=? WHERE id=?",
                    (utc_now_iso(), reminder_id),
                )
            return _decode_reminder(
                conn.execute("SELECT * FROM reminders WHERE id=?", (reminder_id,)).fetchone()
            )

    def claim_due_reminders(self, now_iso: str, limit: int = 20) -> list[dict[str, Any]]:
        """Atomically claim up to ``limit`` due reminders for delivery.

        Claimed rows move pending -> delivering and their attempt counter is
        incremented here, so a crash mid-delivery cannot lose an attempt.
        Expired rows and rows waiting out a delivery backoff are skipped.
        """
        with self.transaction() as conn:
            rows = conn.execute(
                "SELECT id FROM reminders WHERE status='pending' AND due_at <= ?"
                " AND (expires_at IS NULL OR expires_at > ?)"
                " AND (next_attempt_at IS NULL OR next_attempt_at <= ?)"
                " ORDER BY due_at, rowid LIMIT ?",
                (now_iso, now_iso, now_iso, int(limit)),
            ).fetchall()
            claimed: list[dict[str, Any]] = []
            for row in rows:
                conn.execute(
                    "UPDATE reminders SET status='delivering', attempts=attempts+1, updated_at=?"
                    " WHERE id=? AND status='pending'",
                    (now_iso, row["id"]),
                )
                fresh = conn.execute(
                    "SELECT * FROM reminders WHERE id=?", (row["id"],)
                ).fetchone()
                if fresh is not None:
                    claimed.append(_decode_reminder(fresh) or {})
        return claimed

    def recover_stale_claims(
        self, now_iso: str, *, older_than_s: float, max_attempts: int
    ) -> dict[str, int]:
        """Recover rows stuck in 'delivering' after a crash or restart.

        A claim moves a row to status='delivering' and stamps ``updated_at``.
        If the service dies mid-delivery the row stays 'delivering' forever and
        is never retried. This scans for rows whose claim timestamp is older
        than ``older_than_s`` (a threshold safely longer than the delivery
        timeout, so a live in-flight claim is never stolen) and, while the
        attempt budget remains, returns the row to pending for retry; otherwise
        it marks the row failed with a clear ``last_error``. The harness
        delivery id is derived from the reminder, so a retry is idempotent.

        Returns a count of rows recovered to pending and rows marked failed.
        """
        now_epoch = iso_to_epoch(now_iso)
        if now_epoch is None:
            return {"recovered": 0, "failed": 0}
        cutoff = epoch_to_iso(now_epoch - float(older_than_s))
        recovered = 0
        failed = 0
        with self.transaction() as conn:
            rows = conn.execute(
                "SELECT id, attempts FROM reminders WHERE status='delivering'"
                " AND updated_at <= ? ORDER BY due_at, rowid",
                (cutoff,),
            ).fetchall()
            for row in rows:
                attempts = int(row["attempts"] or 0)
                if attempts >= int(max_attempts):
                    conn.execute(
                        "UPDATE reminders SET status='failed',"
                        " last_error='delivery attempt budget exhausted after stale claim',"
                        " next_attempt_at=NULL, updated_at=? WHERE id=? AND status='delivering'",
                        (now_iso, row["id"]),
                    )
                    failed += 1
                else:
                    conn.execute(
                        "UPDATE reminders SET status='pending',"
                        " last_error='recovered stale delivering claim',"
                        " next_attempt_at=?, updated_at=? WHERE id=? AND status='delivering'",
                        (now_iso, now_iso, row["id"]),
                    )
                    recovered += 1
        return {"recovered": recovered, "failed": failed}

    def mark_reminder_delivered(
        self, reminder_id: str, now_iso: str, *, now_epoch: float | None = None
    ) -> dict[str, Any] | None:
        """Record a delivered reminder; a recurring one schedules its next occurrence.

        The next occurrence is deterministic: the same row keeps its id and
        ``due_at`` advances by ``repeat_s`` until it is in the future, so a
        service outage never fires a burst of stale occurrences. The delivery
        id the harness sees is derived from the reminder id and the occurrence
        due time, so retrying the same occurrence is idempotent. When
        ``repeat_until`` has passed, the series finishes as delivered.
        """
        import time as _time

        with self.transaction() as conn:
            row = conn.execute("SELECT * FROM reminders WHERE id=?", (reminder_id,)).fetchone()
            if row is None:
                return None
            row = dict(row)
            repeat_s = int(row["repeat_s"] or 0)
            if repeat_s <= 0:
                conn.execute(
                    "UPDATE reminders SET status='delivered', delivered_at=?,"
                    " last_error=NULL, updated_at=? WHERE id=?",
                    (now_iso, now_iso, reminder_id),
                )
                return _decode_reminder(
                    conn.execute("SELECT * FROM reminders WHERE id=?", (reminder_id,)).fetchone()
                )
            if now_epoch is None:
                now_epoch = iso_to_epoch(now_iso)
            if now_epoch is None:
                now_epoch = _time.time()
            due_epoch = iso_to_epoch(row["due_at"])
            if due_epoch is None:
                due_epoch = now_epoch
            guard = 0
            while due_epoch <= now_epoch and guard < 100_000:
                due_epoch += repeat_s
                guard += 1
            repeat_until_epoch = iso_to_epoch(row.get("repeat_until"))
            if repeat_until_epoch is not None and due_epoch > repeat_until_epoch:
                conn.execute(
                    "UPDATE reminders SET status='delivered', delivered_at=?,"
                    " last_error=NULL, updated_at=? WHERE id=?",
                    (now_iso, now_iso, reminder_id),
                )
            else:
                conn.execute(
                    "UPDATE reminders SET status='pending', due_at=?, attempts=0,"
                    " next_attempt_at=NULL, delivered_at=NULL, last_error=NULL, updated_at=?"
                    " WHERE id=?",
                    (epoch_to_iso(due_epoch), now_iso, reminder_id),
                )
            return _decode_reminder(
                conn.execute("SELECT * FROM reminders WHERE id=?", (reminder_id,)).fetchone()
            )

    def mark_reminder_queued(self, reminder_id: str, now_iso: str) -> dict[str, Any] | None:
        """Park a reminder whose harness has no live injection (PI today).

        Queued is terminal for delivery: the row stays listed for a future
        transport to pick up, and is never marked failed for it.
        """
        with self.transaction() as conn:
            row = conn.execute("SELECT * FROM reminders WHERE id=?", (reminder_id,)).fetchone()
            if row is None:
                return None
            conn.execute(
                "UPDATE reminders SET status='queued', updated_at=? WHERE id=?",
                (now_iso, reminder_id),
            )
            return _decode_reminder(
                conn.execute("SELECT * FROM reminders WHERE id=?", (reminder_id,)).fetchone()
            )

    def mark_reminder_failed(
        self, reminder_id: str, error: str, next_attempt_at: str | None
    ) -> dict[str, Any] | None:
        """Record a failed delivery.

        ``next_attempt_at`` None means the attempt budget is exhausted and the
        reminder is finished (status 'failed'); otherwise it returns to
        pending to retry at that time. The attempt counter was already
        incremented when the reminder was claimed.
        """
        with self.transaction() as conn:
            row = conn.execute("SELECT * FROM reminders WHERE id=?", (reminder_id,)).fetchone()
            if row is None:
                return None
            status = "pending" if next_attempt_at is not None else "failed"
            conn.execute(
                "UPDATE reminders SET status=?, last_error=?, next_attempt_at=?, updated_at=?"
                " WHERE id=?",
                (status, str(error or "")[:500], next_attempt_at, utc_now_iso(), reminder_id),
            )
            return _decode_reminder(
                conn.execute("SELECT * FROM reminders WHERE id=?", (reminder_id,)).fetchone()
            )

    def cancel_expired_reminders(self, now_iso: str) -> int:
        """Cancel pending or queued reminders past their ``expires_at``."""
        cur = self.execute(
            "UPDATE reminders SET status='cancelled', last_error='expired', updated_at=?"
            " WHERE status IN ('pending','queued') AND expires_at IS NOT NULL AND expires_at <= ?",
            (now_iso, now_iso),
        )
        return cur.rowcount

    def list_queued_pi_reminders(self, session_id: str | None = None) -> list[dict[str, Any]]:
        """Queued PI reminders, oldest due first, for a future RPC transport."""
        sql = "SELECT * FROM reminders WHERE harness='pi' AND status='queued'"
        params: list[Any] = []
        if session_id:
            sql += " AND session_id=?"
            params.append(session_id)
        sql += " ORDER BY due_at, rowid"
        return [_decode_reminder(row) for row in self.fetchall(sql, params)]

    def find_pending_digest(self, subscription_id: str, job_id: str) -> dict[str, Any] | None:
        """The open progress digest for one subscription and job, if any."""
        return _decode_reminder(
            self.fetchone(
                "SELECT * FROM reminders WHERE kind='digest' AND subscription_id=?"
                " AND job_id=? AND status='pending' ORDER BY due_at, rowid",
                (subscription_id, job_id),
            )
        )

    def append_to_digest(self, reminder_id: str, line: str, now_iso: str) -> dict[str, Any] | None:
        """Coalesce one more line into a pending digest, bounded.

        The first line is the digest header and stays; when the text would
        exceed :data:`MAX_REMINDER_TEXT_CHARS` the oldest coalesced lines are
        dropped so the newest progress always survives. The bound is enforced
        deterministically by :func:`bounded_digest_text`, which never leaves a
        truncated partial newest line in the middle of the text.
        """
        row = self.get_reminder(reminder_id)
        if row is None:
            return None
        text = str(row["text"])
        lines = text.splitlines()
        header = lines[0] if lines else ""
        body = lines[1:] if lines else []
        merged = bounded_digest_text(header, body, line)
        self.execute(
            "UPDATE reminders SET text=?, updated_at=? WHERE id=?", (merged, now_iso, reminder_id)
        )
        return self.get_reminder(reminder_id)

    def flush_digest(self, reminder_id: str, now_iso: str) -> dict[str, Any] | None:
        """Make a pending digest due now (a terminal event arrived)."""
        self.execute(
            "UPDATE reminders SET due_at=?, updated_at=? WHERE id=? AND status='pending'",
            (now_iso, now_iso, reminder_id),
        )
        return self.get_reminder(reminder_id)

    def event_receipt_exists(
        self, subscription_id: str, job_id: str, event_rowid: int
    ) -> bool:
        """True if this event rowid was already folded into a subscription's digest.

        Progress-digest coalescing has no per-event idempotency key (only the
        immediate outbox does), so a crash between the digest mutation and the
        cursor advance would otherwise re-append the same line on replay. The
        receipt makes that replay a no-op.
        """
        row = self.fetchone(
            "SELECT 1 FROM subscription_event_receipts WHERE subscription_id=?"
            " AND job_id=? AND event_rowid=?",
            (subscription_id, job_id, int(event_rowid)),
        )
        return row is not None

    def record_event_receipt(
        self, subscription_id: str, job_id: str, event_rowid: int, now_iso: str
    ) -> None:
        """Record that an event rowid was folded into a subscription's digest.

        Idempotent: a repeat insert is ignored. Callers fold this write into the
        same transaction as the digest mutation so the receipt and the digest
        text commit together or not at all.
        """
        self.execute(
            "INSERT OR IGNORE INTO subscription_event_receipts"
            " (subscription_id, job_id, event_rowid, created_at) VALUES (?,?,?,?)",
            (subscription_id, job_id, int(event_rowid), now_iso),
        )

    def create_reminders_bulk(self, specs: Sequence[dict[str, Any]]) -> int:
        """Insert reminder rows in one transaction; returns rows inserted.

        Used to fan one job event out to every matching subscription
        atomically. A spec whose ``idempotency_key`` already exists is
        skipped, so a replay never double-enqueues.
        """
        inserted = 0
        with self.transaction() as conn:
            for spec in specs:
                key = spec.get("idempotency_key")
                if key is not None:
                    exists = conn.execute(
                        "SELECT 1 FROM reminders WHERE idempotency_key=?", (key,)
                    ).fetchone()
                    if exists is not None:
                        continue
                conn.execute(
                    "INSERT INTO reminders (id, kind, harness, session_id, cwd, job_id,"
                    " subscription_id, text, description, metadata_json, delivery, resume,"
                    " due_at, repeat_s, repeat_until, status, attempts, idempotency_key,"
                    " source, created_by, expires_at, created_at, updated_at)"
                    " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,'pending',0,?,?,?,?,?,?)",
                    (
                        new_id("rem"),
                        spec.get("kind", "reminder"),
                        spec["harness"],
                        spec["session_id"],
                        spec.get("cwd"),
                        spec.get("job_id"),
                        spec.get("subscription_id"),
                        spec["text"],
                        spec.get("description", "Curator reminder"),
                        json.dumps(spec.get("metadata") or {}, sort_keys=True),
                        spec.get("delivery", "queue"),
                        int(bool(spec.get("resume", True))),
                        spec["due_at"],
                        spec.get("repeat_s"),
                        spec.get("repeat_until"),
                        key,
                        spec.get("source", "subscription"),
                        spec.get("created_by"),
                        spec.get("expires_at"),
                        spec.get("now") or utc_now_iso(),
                        spec.get("now") or utc_now_iso(),
                    ),
                )
                inserted += 1
        return inserted

    # ------------------------------------------------------- subscriptions
    def create_subscription(
        self,
        *,
        harness: str,
        session_id: str,
        cwd: str | None = None,
        label: str | None = None,
        job_id: str | None = None,
        events: list[str] | None = None,
        delivery: str = "queue",
        urgent_delivery: str = "steer",
        resume: bool = True,
        digest_interval_s: int = 600,
        now: str | None = None,
    ) -> dict[str, Any]:
        """Register a durable job-event subscription.

        ``job_id`` None subscribes to every job. ``events`` None selects the
        default event set the notifier applies. The durable cursor starts at
        the high-water mark of ``job_events`` captured atomically in the same
        transaction that inserts the row, so events appended before the
        subscription exist are never replayed; only events after it are
        delivered.

        ``cwd`` is optional informational metadata for OpenCode delivery:
        subscriptions can be created without it, and a stale, moved, or
        absent cwd is accepted as-is. Delivery is keyed by session id; the
        harness resolves a stable existing runtime directory at send time.
        """
        if harness not in REMINDER_HARNESSES:
            raise StoreError(f"harness must be one of: {', '.join(REMINDER_HARNESSES)}")
        if not str(session_id or "").strip():
            raise StoreError("session_id is required")
        if delivery not in SUBSCRIPTION_DELIVERIES:
            raise StoreError(f"delivery must be one of: {', '.join(SUBSCRIPTION_DELIVERIES)}")
        if urgent_delivery not in SUBSCRIPTION_DELIVERIES:
            raise StoreError(f"urgent_delivery must be one of: {', '.join(SUBSCRIPTION_DELIVERIES)}")
        if (
            isinstance(digest_interval_s, bool)
            or not isinstance(digest_interval_s, int)
            or not 0 <= digest_interval_s <= 7 * 86400
        ):
            raise StoreError("digest_interval_s must be an integer from 0 to 604800")
        if events is not None and (
            not isinstance(events, list) or any(not isinstance(item, str) for item in events)
        ):
            raise StoreError("events must be a list of event names")
        stamp = now or utc_now_iso()
        subscription_id = new_id("sub")
        events_json = json.dumps(sorted(set(events))) if events is not None else None
        with self.transaction() as conn:
            # Capture the high-water mark of job_events in the same transaction
            # that inserts the subscription, so a new subscription never replays
            # historical events: its cursor starts at the newest event rowid.
            cursor = int(
                conn.execute("SELECT COALESCE(MAX(rowid), 0) FROM job_events").fetchone()[0]
            )
            conn.execute(
                "INSERT INTO job_subscriptions (id, harness, session_id, cwd, label, job_id,"
                " events_json, delivery, urgent_delivery, resume, digest_interval_s, status,"
                " last_event_rowid, created_at, updated_at)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,'active',?,?,?)",
                (
                    subscription_id, harness, session_id, cwd, label, job_id,
                    events_json, delivery, urgent_delivery, int(bool(resume)),
                    digest_interval_s, cursor, stamp, stamp,
                ),
            )
        row = self.get_subscription(subscription_id)
        assert row is not None
        return row

    def get_subscription(self, subscription_id: str) -> dict[str, Any] | None:
        return _decode_subscription(
            self.fetchone("SELECT * FROM job_subscriptions WHERE id=?", (subscription_id,))
        )

    def list_subscriptions(
        self,
        *,
        status: str | None = None,
        session_id: str | None = None,
        job_id: str | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        """Subscriptions matching every given filter, newest first."""
        sql = "SELECT * FROM job_subscriptions WHERE 1=1"
        params: list[Any] = []
        for column, value in (
            ("status", status),
            ("session_id", session_id),
            ("job_id", job_id),
        ):
            if value is not None:
                sql += f" AND {column}=?"
                params.append(value)
        sql += " ORDER BY created_at DESC, rowid DESC LIMIT ?"
        params.append(int(limit))
        return [_decode_subscription(row) for row in self.fetchall(sql, params)]

    def subscriptions_for_job(self, job_id: str) -> list[dict[str, Any]]:
        """Active subscriptions watching one job: job-specific plus all-jobs."""
        rows = self.fetchall(
            "SELECT * FROM job_subscriptions WHERE status='active' AND (job_id IS NULL OR job_id=?)"
            " ORDER BY created_at, rowid",
            (job_id,),
        )
        return [_decode_subscription(row) for row in rows]

    def set_subscription_status(
        self, subscription_id: str, status: str, now_iso: str | None = None
    ) -> dict[str, Any] | None:
        """Pause, resume, or cancel one subscription."""
        if status not in SUBSCRIPTION_STATUSES:
            raise StoreError(f"status must be one of: {', '.join(SUBSCRIPTION_STATUSES)}")
        stamp = now_iso or utc_now_iso()
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM job_subscriptions WHERE id=?", (subscription_id,)
            ).fetchone()
            if row is None:
                return None
            conn.execute(
                "UPDATE job_subscriptions SET status=?, updated_at=? WHERE id=?",
                (status, stamp, subscription_id),
            )
        return self.get_subscription(subscription_id)

    def end_session_subscriptions(self, harness: str, session_id: str) -> int:
        """Cancel every subscription of a session that no longer exists, and its waiting reminders."""
        stamp = utc_now_iso()
        with self.transaction() as conn:
            conn.execute(
                "UPDATE reminders SET status='cancelled', last_error='session is gone', updated_at=?"
                " WHERE harness=? AND session_id=? AND status IN ('pending', 'queued')",
                (stamp, harness, session_id),
            )
            return conn.execute(
                "UPDATE job_subscriptions SET status='cancelled', updated_at=?"
                " WHERE harness=? AND session_id=? AND status<>'cancelled'",
                (stamp, harness, session_id),
            ).rowcount

    def cancel_subscription(self, subscription_id: str) -> dict[str, Any] | None:
        """Cancel a subscription; idempotent for an already cancelled row."""
        return self.set_subscription_status(subscription_id, "cancelled")

    def advance_subscription_cursor(
        self, subscription_id: str, rowid: int, now_iso: str
    ) -> None:
        """Move the durable cursor forward; never backwards."""
        self.execute(
            "UPDATE job_subscriptions SET last_event_rowid=MAX(last_event_rowid, ?), updated_at=?"
            " WHERE id=?",
            (int(rowid), now_iso, subscription_id),
        )

    def events_since_rowid(self, after_rowid: int, limit: int = 500) -> list[dict[str, Any]]:
        """Job events after a durable cursor, oldest first, bounded.

        The cursor is ``job_events.rowid``, which is stable across restarts,
        so a subscriber resumes exactly where it stopped and never replays.
        """
        rows = self.fetchall(
            "SELECT rowid, job_id, sequence, type, payload_json, created_at FROM job_events"
            " WHERE rowid > ? ORDER BY rowid LIMIT ?",
            (int(after_rowid), int(limit)),
        )
        for row in rows:
            row["payload"] = json.loads(row.pop("payload_json") or "{}")
        return rows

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
                conn.execute("DELETE FROM review_comments WHERE job_id=?", (job_id,))
                conn.execute("DELETE FROM api_idempotency WHERE job_id=?", (job_id,))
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

    # ------------------------------------------------------- review comments
    def create_review_comment(
        self,
        *,
        job_id: str,
        author_kind: str,  # 'person' | 'ai'
        path: str,  # file path, empty for general comments
        side: str,  # 'old' | 'new'
        line: int | None,  # single line number (1-based), None/0 for general comments
        start_line: int | None,  # range start (inclusive)
        end_line: int | None,  # range end (inclusive)
        body: str,
        author: str,
        severity: str | None = None,  # 'high' | 'medium' | 'low' | None
        head_sha: str = "",
        suggestion: str | None = None,
        draft: bool = True,
        verdict_ref: str | None = None,
        now: str | None = None,
    ) -> dict[str, Any]:
        """Insert a review comment (human or AI)."""
        if author_kind not in ("person", "ai"):
            raise StoreError("author_kind must be 'person' or 'ai'")
        if side not in ("old", "new"):
            raise StoreError("side must be 'old' or 'new'")
        # General comments: path can be empty, line/start_line can be 0/None
        if path and path.strip():
            # File-specific comment: need at least line or start_line
            if line is None and start_line is None:
                raise StoreError("line or start_line is required for file-specific comments")
            if line is not None and line < 1:
                raise StoreError("line must be a positive integer")
            if start_line is not None and start_line < 1:
                raise StoreError("start_line must be a positive integer")
            if end_line is not None and start_line is not None and end_line < start_line:
                raise StoreError("end_line must be >= start_line")
        if not str(body or "").strip():
            raise StoreError("body is required")
        if not str(author or "").strip():
            raise StoreError("author is required")
        if severity is not None and severity not in ("high", "medium", "low"):
            raise StoreError("severity must be 'high', 'medium', or 'low'")
        stamp = now or utc_now_iso()
        comment_id = new_id("rc")
        line_val = line or 0
        start_line_val = start_line or 0
        end_line_val = end_line or 0
        self.execute(
            """INSERT INTO review_comments (id, job_id, author_kind, file_path, side, line,
               start_line, end_line, body, author, severity, head_sha, suggestion,
               draft, verdict_ref, created_at, updated_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                comment_id,
                job_id,
                author_kind,
                path,
                side,
                line_val,
                start_line_val,
                end_line_val,
                body,
                author,
                severity,
                head_sha,
                suggestion,
                int(draft),
                verdict_ref,
                stamp,
                stamp,
            ),
        )
        return self.get_review_comment(comment_id)

    def get_review_comment(self, comment_id: str) -> dict[str, Any] | None:
        return self.fetchone("SELECT * FROM review_comments WHERE id=?", (comment_id,))

    def list_review_comments(
        self,
        job_id: str,
        *,
        draft: bool | None = None,
        verdict_ref: str | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        """Comments for a job, optionally filtered by draft state or verdict."""
        sql = "SELECT * FROM review_comments WHERE job_id=?"
        params: list[Any] = [job_id]
        if draft is not None:
            sql += " AND draft=?"
            params.append(int(draft))
        if verdict_ref is not None:
            sql += " AND verdict_ref=?"
            params.append(verdict_ref)
        sql += " ORDER BY created_at, rowid LIMIT ?"
        params.append(int(limit))
        return self.fetchall(sql, params)

    def update_review_comment(
        self,
        comment_id: str,
        *,
        body: str | None = None,
        side: str | None = None,
        line: int | None = None,
        start_line: int | None = None,
        end_line: int | None = None,
        author: str | None = None,
        severity: str | None = None,
        resolved: bool | None = None,
        suggestion: str | None = None,
        draft: bool | None = None,
        now: str | None = None,
    ) -> dict[str, Any] | None:
        """Update a draft comment. Only draft comments can be updated (except resolved)."""
        with self.transaction() as conn:
            row = conn.execute("SELECT * FROM review_comments WHERE id=?", (comment_id,)).fetchone()
            if row is None:
                return None
            if int(row["draft"]) == 0 and any(
                value is not None
                for value in (
                    body, side, line, start_line, end_line, author,
                    severity, suggestion, draft,
                )
            ):
                # Only 'resolved' may change on a finalized comment.
                raise StoreError("only draft comments can be updated (except 'resolved')")
            updates: list[str] = []
            params: list[Any] = []
            if body is not None:
                if not str(body or "").strip():
                    raise StoreError("body cannot be empty")
                updates.append("body=?")
                params.append(body)
            if side is not None:
                if side not in ("old", "new"):
                    raise StoreError("side must be 'old' or 'new'")
                updates.append("side=?")
                params.append(side)
            if line is not None:
                if line < 0:
                    raise StoreError("line must be >= 0")
                updates.append("line=?")
                params.append(line)
            if start_line is not None:
                if start_line < 0:
                    raise StoreError("start_line must be >= 0")
                updates.append("start_line=?")
                params.append(start_line)
            if end_line is not None:
                if end_line < (start_line or row["start_line"] or 0):
                    raise StoreError("end_line must be >= start_line")
                updates.append("end_line=?")
                params.append(end_line)
            if author is not None:
                if not str(author or "").strip():
                    raise StoreError("author cannot be empty")
                updates.append("author=?")
                params.append(author)
            if severity is not None:
                if severity not in ("high", "medium", "low"):
                    raise StoreError("severity must be 'high', 'medium', or 'low'")
                updates.append("severity=?")
                params.append(severity)
            if resolved is not None:
                updates.append("resolved=?")
                params.append(int(resolved))
            if suggestion is not None:
                updates.append("suggestion=?")
                params.append(suggestion)
            if draft is not None:
                updates.append("draft=?")
                params.append(int(draft))
            if not updates:
                return dict(row)
            updates.append("updated_at=?")
            params.append(now or utc_now_iso())
            params.append(comment_id)
            conn.execute(f"UPDATE review_comments SET {', '.join(updates)} WHERE id=?", params)
        return self.get_review_comment(comment_id)

    def delete_review_comment(self, comment_id: str) -> bool:
        """Delete a draft comment. Only draft comments can be deleted."""
        with self.transaction() as conn:
            row = conn.execute("SELECT * FROM review_comments WHERE id=?", (comment_id,)).fetchone()
            if row is None:
                return False
            if int(row["draft"]) == 0:
                raise StoreError("only draft comments can be deleted")
            conn.execute("DELETE FROM review_comments WHERE id=?", (comment_id,))
        return True

    def finalize_review_comments(
        self, job_id: str, verdict_ref: str, now: str | None = None
    ) -> int:
        """Mark all draft comments for a job as finalized under a verdict.

        Called when a human submits a verdict. The draft flag is cleared and
        verdict_ref is set. Returns the number of comments finalized.
        """
        stamp = now or utc_now_iso()
        cur = self.execute(
            "UPDATE review_comments SET draft=0, verdict_ref=?, updated_at=? WHERE job_id=? AND draft=1",
            (verdict_ref, stamp, job_id),
        )
        return cur.rowcount

    def mark_comments_outdated(
        self, job_id: str, head_sha: str, now: str | None = None
    ) -> int:
        """Mark comments as outdated when a new commit is pushed.

        Comments are outdated if their head_sha != the new head_sha.
        """
        stamp = now or utc_now_iso()
        cur = self.execute(
            "UPDATE review_comments SET outdated=1, updated_at=? WHERE job_id=? AND head_sha != ?",
            (stamp, job_id, head_sha),
        )
        return cur.rowcount

    # ---------------------------------------------------------- idempotency
    def get_idempotency_response(
        self, scope: str, job_id: str, idempotency_key: str
    ) -> dict[str, Any] | None:
        """Return a stored response payload, or None if not present/complete."""
        row = self.fetchone(
            "SELECT response_json FROM api_idempotency WHERE scope=? AND job_id=? AND idempotency_key=?",
            (scope, job_id, idempotency_key),
        )
        if row is None or not row.get("response_json"):
            return None
        try:
            return json.loads(row["response_json"])
        except (TypeError, ValueError):
            return None

    def claim_idempotency(self, scope: str, job_id: str, idempotency_key: str) -> bool:
        """Atomically claim a key. False when another request already owns it."""
        try:
            self.execute(
                "INSERT INTO api_idempotency (scope, job_id, idempotency_key, response_json, created_at)"
                " VALUES (?,?,?,NULL,?)",
                (scope, job_id, idempotency_key, utc_now_iso()),
            )
            return True
        except sqlite3.IntegrityError:
            return False

    def store_idempotency_response(
        self, scope: str, job_id: str, idempotency_key: str, response: dict[str, Any]
    ) -> None:
        """Persist the response body and status for an already claimed key."""
        self.execute(
            "UPDATE api_idempotency SET response_json=? WHERE scope=? AND job_id=? AND idempotency_key=?",
            (json.dumps(response, sort_keys=True), scope, job_id, idempotency_key),
        )

    def release_idempotency(self, scope: str, job_id: str, idempotency_key: str) -> None:
        """Release an unfinished claim after a failed request."""
        self.execute(
            "DELETE FROM api_idempotency WHERE scope=? AND job_id=? AND idempotency_key=?"
            " AND response_json IS NULL",
            (scope, job_id, idempotency_key),
        )

    # ------------------------------------------------------- work tracking
    # The work-done tally reads jobs, job_events, attempts and reviews
    # directly on every request, so nothing is materialised and a job that
    # changes state can never leave a stale aggregate behind. The store only
    # offers the pieces: finish stats saved on the job when it finishes (they
    # survive deletion of the worktree), the event and attempt windows the API
    # aggregates, and the plan-item heading. A number that was never saved
    # stays NULL: unknown, never an invented zero.
    def save_job_finish_stats(
        self,
        job_id: str,
        *,
        commits: int | None,
        lines_added: int | None,
        lines_removed: int | None,
        files_changed: int | None,
        work_seconds: int | None,
        excluded_shas: Sequence[str] | None = None,
    ) -> None:
        """Save commit and line stats on the job when it finishes.

        ``excluded_shas`` are the shas that must not count in the tally:
        merge commits and commits that came in from the main branch.
        """
        self.execute(
            "UPDATE jobs SET commits_on_finish=?, lines_added_on_finish=?, lines_removed_on_finish=?,"
            " files_changed_on_finish=?, work_seconds_on_finish=?, work_excluded_shas_json=? WHERE id=?",
            (
                commits,
                lines_added,
                lines_removed,
                files_changed,
                work_seconds,
                json.dumps(list(excluded_shas)) if excluded_shas is not None else None,
                job_id,
            ),
        )

    def get_job_finish_stats(self, job_id: str) -> dict[str, Any] | None:
        """The saved finish stats for a job, or None when the job is unknown."""
        return self.fetchone(
            "SELECT commits_on_finish, lines_added_on_finish, lines_removed_on_finish,"
            " files_changed_on_finish, work_seconds_on_finish, work_excluded_shas_json"
            " FROM jobs WHERE id=?",
            (job_id,),
        )

    def mark_work_stats_backfilled(self, job_id: str) -> None:
        """Remember that a job's finish stats were filled in, or tried once."""
        self.execute("UPDATE jobs SET work_stats_backfilled=1 WHERE id=?", (job_id,))

    def jobs_needing_work_stats(self, limit: int) -> list[dict[str, Any]]:
        """Done jobs whose finish stats were never saved or attempted."""
        return self.fetchall(
            "SELECT id, worktree, base_sha FROM jobs"
            " WHERE work_stats_backfilled=0 AND state='done'"
            " ORDER BY updated_at LIMIT ?",
            (limit,),
        )

    def set_plan_item(self, job_id: str, plan_item: str) -> None:
        """The heading in the project's plan file a finished job matches."""
        self.execute(
            "UPDATE jobs SET plan_item=? WHERE id=?", (plan_item.strip()[:500] or None, job_id)
        )

    def job_approved_before(self, job_id: str, before_iso: str) -> bool:
        """Whether a person or the AI already accepted the job at or before a time.

        A reconcile that only confirms an older decision must not count the
        job as finished a second time, in a later period.
        """
        rows = self.fetchall(
            "SELECT type, payload_json FROM job_events"
            " WHERE job_id=? AND type IN ('REVIEWED', 'AI_REVIEW_APPROVED', 'PUSHED_RECONCILED')"
            " AND created_at <= ?",
            (job_id, before_iso),
        )
        for row in rows:
            event_type = str(row["type"])
            if event_type == "AI_REVIEW_APPROVED":
                return True
            try:
                payload = json.loads(row["payload_json"] or "{}")
            except ValueError:
                continue
            decision = str(payload.get("decision") or "")
            if event_type == "REVIEWED" and decision in ("accepted", "accepted_with_fixes"):
                return True
            if event_type == "PUSHED_RECONCILED" and decision == "committed_and_pushed":
                return True
        return False

    def work_events(self, from_iso: str, to_iso: str) -> list[dict[str, Any]]:
        """The job events the work tally reads inside a UTC range, oldest first, without the commits."""
        return self.fetchall(
            "SELECT job_id, type, payload_json, created_at FROM job_events"
            " WHERE type IN ('REVIEWED', 'AI_REVIEW_APPROVED', 'PUSHED_RECONCILED', 'CANCELLED')"
            " AND created_at >= ? AND created_at <= ?"
            " ORDER BY created_at, job_id, sequence",
            (from_iso, to_iso),
        )

    def work_commits(self, from_iso: str, to_iso: str) -> list[tuple[str, str, str | None]]:
        """(created_at, job_id, sha) of the commits inside a UTC range, oldest first.

        They are nearly all the events, so they come as plain values and SQLite
        reads the sha out of the payload.
        """
        return [
            tuple(row)
            for row in self.conn.execute(
                "SELECT created_at, job_id,"
                " CASE WHEN json_valid(payload_json) THEN json_extract(payload_json, '$.sha') END"
                " FROM job_events WHERE type='COMMIT' AND created_at >= ? AND created_at <= ?"
                " ORDER BY created_at",
                (from_iso, to_iso),
            )
        ]

    def work_events_for_jobs(self, job_ids: Sequence[str], types: Sequence[str]) -> list[dict[str, Any]]:
        """Events of the given types for a set of jobs, over all time.

        The finished-features list needs a feature's whole commit and push
        history, which can predate the queried range.
        """
        if not job_ids or not types:
            return []
        job_marks = ", ".join("?" for _ in job_ids)
        type_marks = ", ".join("?" for _ in types)
        return self.fetchall(
            "SELECT job_id, type, payload_json, created_at FROM job_events"
            f" WHERE job_id IN ({job_marks}) AND type IN ({type_marks})"
            " ORDER BY job_id, created_at, sequence",
            [*job_ids, *types],
        )

    def work_jobs(self, job_ids: Sequence[str]) -> list[dict[str, Any]]:
        """The job rows the tally needs for a set of ids."""
        if not job_ids:
            return []
        marks = ", ".join("?" for _ in job_ids)
        return self.fetchall(
            "SELECT id, worktree, project, title, brief_path, created_at, state, plan_item,"
            " commits_on_finish, lines_added_on_finish, lines_removed_on_finish,"
            " files_changed_on_finish, work_seconds_on_finish, work_excluded_shas_json"
            f" FROM jobs WHERE id IN ({marks})",
            list(job_ids),
        )

    def work_jobs_by_worktree(self, worktrees: Sequence[str]) -> list[dict[str, Any]]:
        """Every job that ran in the given worktrees, the feature's rounds."""
        if not worktrees:
            return []
        marks = ", ".join("?" for _ in worktrees)
        return self.fetchall(
            "SELECT id, worktree, project, title, brief_path, created_at, state, plan_item,"
            " commits_on_finish, lines_added_on_finish, lines_removed_on_finish,"
            " files_changed_on_finish, work_seconds_on_finish, work_excluded_shas_json"
            f" FROM jobs WHERE worktree IN ({marks}) ORDER BY created_at, id",
            list(worktrees),
        )

    def work_attempts(self, from_iso: str, to_iso: str) -> list[dict[str, Any]]:
        """Attempts overlapping a UTC range, each with its job's worktree."""
        return self.fetchall(
            "SELECT a.job_id, a.route_id, a.started_at, a.ended_at, j.worktree"
            " FROM attempts a JOIN jobs j ON j.id = a.job_id"
            " WHERE a.started_at <= ? AND (a.ended_at IS NULL OR a.ended_at >= ?)"
            " ORDER BY a.started_at",
            (to_iso, from_iso),
        )

    def work_reviews(self, job_ids: Sequence[str]) -> list[dict[str, Any]]:
        """Review rows for a set of jobs, oldest round first per job."""
        if not job_ids:
            return []
        marks = ", ".join("?" for _ in job_ids)
        return self.fetchall(
            "SELECT job_id, round, decision, ci_evidence_json, created_at FROM reviews"
            f" WHERE job_id IN ({marks}) ORDER BY job_id, round",
            list(job_ids),
        )

    def work_route_models(self, route_ids: Sequence[str]) -> dict[str, str]:
        """Map route id to the model name the route serves."""
        if not route_ids:
            return {}
        marks = ", ".join("?" for _ in route_ids)
        rows = self.fetchall(
            f"SELECT id, native_id FROM routes WHERE id IN ({marks})", list(route_ids)
        )
        return {str(r["id"]): str(r["native_id"] or r["id"]) for r in rows}

    def work_tree(self) -> list[str]:
        """Every distinct worktree string on record, for the project list."""
        rows = self.fetchall(
            "SELECT DISTINCT worktree FROM jobs WHERE worktree IS NOT NULL AND worktree <> ''"
        )
        return [str(r["worktree"]) for r in rows]

    # ----------------------------------------------------------- maintenance
    def sessions_in_use(self) -> set[str]:
        """Sessions a job can still go on in.

        Every session of an open job, and the newest one of each worktree: a
        follow-up job in that worktree goes on where the last one stopped.
        """
        rows = self.fetchall(
            "SELECT a.session_id FROM attempts a JOIN jobs j ON j.id=a.job_id"
            " WHERE a.session_id IS NOT NULL AND (j.state NOT IN ('done', 'cancelled', 'rejected')"
            " OR a.started_at=(SELECT MAX(a2.started_at) FROM attempts a2 JOIN jobs j2 ON j2.id=a2.job_id"
            " WHERE j2.worktree=j.worktree AND a2.session_id IS NOT NULL))"
        )
        return {str(row["session_id"]) for row in rows if row["session_id"]}

    def maintenance_get(self, key: str) -> str | None:
        """Get a maintenance state value by key."""
        row = self.fetchone("SELECT value FROM maintenance_state WHERE key=?", (key,))
        return str(row["value"]) if row else None

    def maintenance_set(self, key: str, value: str, now: str | None = None) -> None:
        """Set a maintenance state value."""
        stamp = now or utc_now_iso()
        self.execute(
            "INSERT INTO maintenance_state (key, value, updated_at) VALUES (?,?,?)"
            " ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
            (key, value, stamp),
        )

    def maintenance_clear(self, key: str) -> None:
        """Clear a maintenance state value."""
        self.execute("DELETE FROM maintenance_state WHERE key=?", (key,))

    def maintenance_job_add(
        self,
        job_id: str,
        worktree: str,
        branch: str,
        state_at_drain: str,
        wip_commit_sha: str | None = None,
        session_id: str | None = None,
        now: str | None = None,
    ) -> None:
        """Record a job that was interrupted during drain."""
        stamp = now or utc_now_iso()
        self.execute(
            "INSERT INTO maintenance_jobs (job_id, worktree, branch, wip_commit_sha, session_id, state_at_drain, created_at)"
            " VALUES (?,?,?,?,?,?,?)"
            " ON CONFLICT(job_id) DO UPDATE SET"
            " worktree=excluded.worktree, branch=excluded.branch,"
            " wip_commit_sha=excluded.wip_commit_sha, session_id=excluded.session_id,"
            " state_at_drain=excluded.state_at_drain",
            (job_id, worktree, branch, wip_commit_sha, session_id, state_at_drain, stamp),
        )

    def maintenance_job_get(self, job_id: str) -> dict[str, Any] | None:
        """Get a maintenance job record."""
        row = self.fetchone("SELECT * FROM maintenance_jobs WHERE job_id=?", (job_id,))
        return dict(row) if row else None

    def maintenance_job_clear(self, job_id: str) -> None:
        """Clear a maintenance job record."""
        self.execute("DELETE FROM maintenance_jobs WHERE job_id=?", (job_id,))

    # Review lock: prevent concurrent reviews (AI, human, self-recovery) of the
    # same job. Taken over an expired lock is one UPDATE with the expiry in its
    # WHERE clause, so two takers cannot both win. Released in a ``finally``.
    def acquire_review_lock(self, job_id: str, owner: str, ttl_s: int = 3600) -> bool:
        """Try to acquire a review lock for a job.

        Returns True if acquired, False if another owner holds a valid lock.
        The lock expires after ``ttl_s`` seconds (default 1 hour).
        """
        now_iso = utc_now_iso()
        expires_at = epoch_to_iso(iso_to_epoch(now_iso) + ttl_s)
        try:
            with self.transaction() as conn:
                conn.execute(
                    """INSERT INTO review_locks (job_id, owner, acquired_at, expires_at)
                       VALUES (?,?,?,?)""",
                    (job_id, owner, now_iso, expires_at),
                )
            return True
        except sqlite3.IntegrityError:
            # Expired-takeover: one atomic UPDATE with expiry in WHERE so two
            # takers cannot both win.
            cur = self.execute(
                "UPDATE review_locks SET owner=?, acquired_at=?, expires_at=? WHERE job_id=? AND expires_at <= ?",
                (owner, now_iso, expires_at, job_id, now_iso),
            )
            return cur.rowcount > 0

    def release_review_lock(self, job_id: str, owner: str) -> bool:
        """Release a review lock if owned by the caller."""
        cur = self.execute(
            "DELETE FROM review_locks WHERE job_id=? AND owner=?", (job_id, owner)
        )
        return cur.rowcount > 0

    def release_all_review_locks(self) -> int:
        """At a start of the service nobody reviews yet: every lock belongs to a run that ended."""
        return self.execute("DELETE FROM review_locks").rowcount

    def is_review_locked(self, job_id: str) -> tuple[bool, str | None]:
        """Check if a job has an active review lock.

        Returns ``(locked, owner)``. If ``locked`` is True, ``owner`` is the
        lock holder. Expired locks are cleaned up.
        """
        row = self.fetchone(
            "SELECT owner, expires_at FROM review_locks WHERE job_id=?", (job_id,)
        )
        if not row:
            return (False, None)
        try:
            exp_epoch = iso_to_epoch(row["expires_at"])
            now = iso_to_epoch(utc_now_iso())
            if exp_epoch and exp_epoch > now:
                return (True, row["owner"])
        except Exception:
            pass
        # Expired - clean up
        self.execute("DELETE FROM review_locks WHERE job_id=?", (job_id,))
        return (False, None)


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
    detail: str = "",
) -> str | None:
    """Record a route failure and update cooldown.

    Failure classes in curator.router.ROUTE_COOLDOWN_STATES set cooldown_until
    to now + router.cooldown_seconds (the provider's own reset time when
    ``detail`` states one). Other failure classes (for example caller_error)
    do not start a cooldown and must not erase an existing one either.

    Some names stand for another model (``gemini-flash-latest``), and the
    refusal then names the real one. That one rests too, on the same service
    only, and its route id is returned.
    """
    import time as _time

    from curator.router import ROUTE_COOLDOWN_STATES, THROTTLE_STATES, cooldown_seconds, named_model

    now = now_epoch if now_epoch is not None else _time.time()
    now_iso = epoch_to_iso(now)

    # Get or create route health record
    existing = store.fetchone("SELECT * FROM route_health WHERE route_id=?", (route_id,))
    if existing:
        failure_count = existing["failure_count"] + 1
        if error_class in ROUTE_COOLDOWN_STATES:
            cooldown_until = epoch_to_iso(now + cooldown_seconds(error_class, detail, now))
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
            epoch_to_iso(now + cooldown_seconds(error_class, detail, now))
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

    name = named_model(detail) if error_class in THROTTLE_STATES else ""
    asked = store.fetchone("SELECT native_id FROM routes WHERE id=?", (route_id,)) if name else None
    if not asked or "/" not in asked["native_id"]:
        return None
    real = store.fetchone(
        "SELECT id FROM routes WHERE lower(native_id)=? AND provider_id=? AND id<>?",
        (f"{asked['native_id'].rsplit('/', 1)[0]}/{name}".lower(), provider_id, route_id),
    )
    if not real:
        return None
    set_route_cooldown(
        store, real["id"], now + cooldown_seconds(error_class, detail, now),
        now_epoch=now, error_class=error_class, detail=detail,
    )
    return str(real["id"])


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


def set_route_cooldown(
    store: Store,
    route_id: str,
    cooldown_until_epoch: float,
    *,
    now_epoch: float,
    error_class: str = "slow_first_word",
    detail: str = "",
) -> None:
    """Set a cooldown on a route until a deadline.

    ``now_epoch`` is the real current time (for timestamps). ``cooldown_until_epoch``
    is the deadline. The reason is auditable via the event log; slow_first_word is not
    recorded as a scored failure class.
    """
    real_now = now_epoch
    now_iso = epoch_to_iso(real_now)
    until_iso = epoch_to_iso(cooldown_until_epoch)
    # slow_first_word is a queue condition, not a scored model failure.
    scored_failure_class = None if error_class == "slow_first_word" else error_class
    failure_at = now_iso

    # Get the model_id and provider_id from the routes table for reference
    route_row = store.fetchone("SELECT model_id, provider_id FROM routes WHERE id=?", (route_id,))
    model_id = route_row["model_id"] if route_row else ""
    provider_id = route_row["provider_id"] if route_row else ""

    existing = store.fetchone("SELECT * FROM route_health WHERE route_id=?", (route_id,))
    if existing:
        # Preserve failure counters/class unless this is a real scored failure.
        last_failure_class = existing["last_failure_class"] if scored_failure_class is None else scored_failure_class
        store.execute(
            """UPDATE route_health SET
               failure_count=?, success_count=?, last_failure_class=?, last_failure_at=?,
               cooldown_until=?, updated_at=?
               WHERE route_id=?""",
            (
                existing["failure_count"],
                existing["success_count"],
                last_failure_class,
                now_iso,
                until_iso,
                now_iso,
                route_id,
            ),
        )
    else:
        # Create new record
        store.execute(
            """INSERT INTO route_health (id, route_id, model_id, provider_id, account_id,
               failure_count, success_count, last_failure_class, last_failure_at,
               cooldown_until, created_at, updated_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                new_id("rh"),
                route_id,
                model_id,
                provider_id,
                None,
                0,
                0,
                scored_failure_class,
                failure_at,
                until_iso,
                now_iso,
                now_iso,
            ),
        )
