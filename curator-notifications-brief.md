# Curator Session Notifications: persistent reminders + job-event subscriptions

## Objective

Make Alpaca Curator an event/notification hub for OpenCode and PI agent sessions.

Two related capabilities are required:

1. **Scheduled session reminders**: a caller can ask Curator to deliver a message to a specific OpenCode or PI session now or later, optionally recurring, with delivery semantics (`steer`, `queue`, or `follow_up`).
2. **Job-event subscriptions / durable outbox**: a designated "main" OpenCode or PI session can subscribe to Curator jobs and receive concise notifications when work progresses or hits an issue — without polling or manual timer loops.

The immediate user use case is: a main OpenCode session launches Curator jobs and asks to be informed of progress, completion, stalls, review findings, and failures. The main session should be able to send reminders to itself (or another session) through Curator, and Curator workers should never write directly to another session's files.

## Baseline and environment

- Repository: Alpaca (`/app/data/curator/worktrees/alpaca-curator-notifications`, cloned from `git@github.com:JMiahMan1/alpaca.git`, branch `main` at `d02b4dc`).
- Python 3.13 container, FastAPI, SQLite, pytest, ruff. Container source tree `/app/curator` is read-only; tests and edits happen in this worktree.
- Base commit includes `curator/harness.py` (OpenCode + PI clients), `curator/store.py` (migrations 001–008), `curator/server.py` (FastAPI app, bearer auth, job endpoints, sweep thread), `curator/api.py` (`CuratorAPI`), `curator/supervisor.py`, `curator/__main__.py`, and docs including `docs/MODEL_CURATOR.md`.
- Do not modify other worktrees, running containers, or live data. Only edit files in this worktree. Commit locally; do not push. Write the Curator JSON report when done as instructed.

## Existing building blocks and constraints

- `curator/store.py` already has per-thread SQLite WAL connections, `execute`, `executemany`, `fetchall`, `fetchone`, `transaction`, `append_event`, `events`, `event_window`, `is_noise_event`, `utc_now_iso`, and `new_id(prefix)`. The latest migration is `_migration_008`; add `_migration_009` and register it in `_MIGRATIONS`. Keep all existing migrations intact.
- `curator/harness.py` `HarnessClient` has `api_get(path, *, cwd)`, `api_post(path, *, cwd)`, session APIs, etc. `OpenCodeClient.api_post` currently runs `[self.binary, "api", "POST", path]` with no request body. The OpenCode 2.5.1 CLI supports `opencode api POST <path> --data <json>` (verified in container). Extend `api_post` with an optional JSON body in a backwards-compatible way.
- OpenCode 2.5.1 supports `POST /api/session/{sessionID}/synthetic` with body fields:
  - `id` (optional idempotency key; reusing same id in another session/kind is 409)
  - `text` (required)
  - `description` (short transcript label)
  - `metadata` (stored, not shown to model)
  - `delivery` (`"steer"` or `"queue"`; null default is steer)
  - `resume` (`bool`; `false` leaves the message in the session inbox without starting the agent)
- `delivery="steer"` injects before the next model call even while the session is working; `"queue"` waits until the current turn ends. This is the primary live push channel.
- OpenCode also has experimental `/api/experimental/automation`, but do **not** depend on it; Curator owns the durable scheduler so it can later work with PI too.
- PI 0.83.0 has no HTTP API; Curator's `PiClient` is one-shot (`pi ... --print --mode json [--session id] prompt`) reading session JSONL files. Do not append to PI session JSONL files and do not spawn a second `pi` process against a possibly-active session. PI supports RPC mode (`pi --mode rpc` JSONL stdin commands `prompt` with `streamingBehavior: steer|followUp`, `steer`, `follow_up`), but switching Curator's PI execution transport is out of scope for this phase.
- `curator/server.py` auth uses `require_token` / `CURATOR_TOKEN`; all new HTTP routes must use the existing auth dependency. There is currently no MCP server in the code; do not build one.
- `curator/supervisor.py` `emit` appends job events to the store; job events are also appended by other code paths and reviews. Durable event fan-out must not rely only on an in-memory supervisor callback.

## Required design

### 1. Durable data model (migration 009)

Add tables (names may vary slightly, but document them and keep them coherent):

**`reminders`** — scheduled or generated notifications:
- `id TEXT PRIMARY KEY` (`rem_...`)
- `harness TEXT NOT NULL` in `('opencode', 'pi')`
- `session_id TEXT NOT NULL`
- `cwd TEXT` optional project/worktree path for OpenCode CLI context
- `job_id TEXT` optional related job
- `subscription_id TEXT` optional source subscription
- `text TEXT NOT NULL` (bounded, e.g. 4000 chars)
- `description TEXT` optional short transcript label (default e.g. `"Curator reminder"`)
- `metadata TEXT` JSON object; default `{}` (bounded, e.g. 8192 bytes)
- `delivery TEXT NOT NULL` in `('steer', 'queue', 'follow_up')`; OpenCode maps `follow_up` to `queue`, PI uses `follow_up` for queueing
- `resume INTEGER NOT NULL DEFAULT 1` (OpenCode resume flag)
- `due_at TEXT NOT NULL` ISO-8601 UTC
- `repeat_s INTEGER` nullable; if set, reschedule next occurrence after successful delivery until `repeat_until`
- `repeat_until TEXT` nullable
- `status TEXT NOT NULL DEFAULT 'pending'` — at least `pending`, `delivering`, `delivered`, `queued`, `failed`, `cancelled`
- `attempts INTEGER NOT NULL DEFAULT 0`, `last_error TEXT`, `next_attempt_at TEXT`
- `idempotency_key TEXT UNIQUE` nullable (for API dedupe)
- `source TEXT` (e.g. `api`, `subscription`, `manual`)
- `created_by TEXT` optional
- `expires_at TEXT` nullable
- `created_at`, `updated_at`, `delivered_at` timestamps
- Indexes on `(status, due_at)`, `(harness, session_id)`, `(job_id)`, `(subscription_id)`

**`job_subscriptions`** — subscriptions of a main session to job events:
- `id TEXT PRIMARY KEY` (`sub_...`)
- `harness TEXT NOT NULL`, `session_id TEXT NOT NULL`, `cwd TEXT`
- `label TEXT` optional (e.g. `"main session"`)
- `job_id TEXT` nullable; null means all jobs (or use an `all_jobs` boolean; document)
- `events TEXT` JSON list of event types; null/empty means default meaningful event set
- `delivery TEXT NOT NULL DEFAULT 'queue'` (`steer` or `queue`)
- `urgent_delivery TEXT NOT NULL DEFAULT 'steer'` (used for issue events such as STALLED/FAILED/NEEDS_HUMAN/AI_REVIEW_FINDINGS when `steer` requested)
- `resume INTEGER NOT NULL DEFAULT 1`
- `digest_interval_s INTEGER NOT NULL DEFAULT 600` (0 disables digest throttling; document bounds)
- `status TEXT NOT NULL DEFAULT 'active'` in `('active', 'paused', 'cancelled')`
- durable event cursor (e.g. `last_event_rowid INTEGER NOT NULL DEFAULT 0`) and `last_digest_at TEXT`
- `created_at`, `updated_at`

Use existing job-events schema to choose a stable durable event cursor/key. `job_events` rows have a job id and per-job sequence; a rowid or composite `(job_id, sequence)` is fine. Deduplicate notifications by `(subscription_id, job_id, sequence)` so restarts/replays never duplicate.

Add store methods with transaction-safe semantics:
- `create_reminder`, `get_reminder`, `list_reminders(filters, limit)`, `cancel_reminder`
- `claim_due_reminders(now, limit)` using an atomic write transaction/claim so concurrent scheduler ticks cannot deliver the same row twice; claim changes `pending` → `delivering` and assigns a claim timestamp/attempt
- `mark_reminder_delivered(id, delivered_at, ...)`; for recurring reminders, atomically schedule the next occurrence (new row or updated row) with a fresh deterministic delivery id; for one-shot keep `delivered`
- `mark_reminder_failed(id, error, next_attempt_at)` with bounded retry/backoff; after max attempts mark `failed`
- `create_subscription`, `get_subscription`, `list_subscriptions`, `cancel_subscription` (and optional pause/resume if easy)
- subscription event fan-out helpers to enqueue durable reminder/outbox rows and update cursor/digest state in one transaction

### 2. Delivery adapters

**OpenCode**
- Extend `OpenCodeClient.api_post(path, *, cwd, body: dict[str, Any] | None = None)`:
  - When `body is None`, preserve existing command exactly.
  - When body is provided, pass JSON via `--data` as a single argv argument (`json.dumps(body, separators=(",", ":"))`). Do not use shell interpolation.
  - Keep return parsing via existing `parse_api_json`.
- Add a clear method (name up to you, e.g. `send_synthetic_message` / `send_reminder`) on `OpenCodeClient` that calls:
  `POST /api/session/{quote(session_id, safe='')}/synthetic`
  with the required payload:
  - `id`: deterministic idempotency ID. Use the reminder ID for one-shot; for recurring occurrences use e.g. `f"{reminder_id}:{due_epoch}"` (stable across retries of the same occurrence).
  - `text`, `description`, `metadata`, `delivery` (`steer`/`queue`; map `follow_up` to `queue`), `resume`
  - `metadata` should include useful machine-readable fields such as `{"kind":"curator.reminder","reminder_id":...,"job_id":...,"event_type":...,"subscription_id":...}` where applicable.
  - `cwd` comes from the reminder/subscription; default sensibly (job worktree for job-targeted subscriptions, otherwise a documented default/config). Fail cleanly if cwd is missing/invalid.
- Preserve existing callers/tests of `api_post` with no body.

**PI**
- Because PI has no safe live injection in the current one-shot transport:
  - Persist PI reminders in the same table with `status='queued'` (or equivalent clearly documented state) when they become due; do **not** spawn `pi`, do not append session JSONL, and do not mark them failed solely because live push is unavailable.
  - Expose them via reminder listing APIs so the next PI session/resume can consume them; add a small store/helper method if useful (e.g. `list_queued_pi_reminders(session_id)` or `claim/ack` helper) and tests proving no subprocess/session-file side effects.
  - Add a clear comment/docs note that live PI `steer`/`follow_up` requires a future RPC transport and is a follow-up. If a safe RPC transport already exists in the worktree, you may use it, but do not regress the existing one-shot path.
- Keep an adapter boundary so adding PI RPC later is isolated from scheduler/API code.

### 3. Scheduler and durable event fan-out

Add a module such as `curator/notifier.py` (or similar) plus minimal wiring in `curator/server.py`:

- Run a daemon `curator-reminders` thread from `create_app` lifespan, independent of the existing sweep thread (which defaults to 6 hours). Add env config such as:
  - `CURATOR_REMINDER_POLL_S` (default ~5 seconds; 0 disables thread for tests if lifecycle checks require)
  - `CURATOR_REMINDER_BATCH` (default ~20)
  - `CURATOR_REMINDER_MAX_ATTEMPTS` (default e.g. 5)
- The loop should:
  1. process due reminders: claim → deliver through the right harness adapter → mark delivered/recurring/failed/queued
  2. process new job events for active subscriptions (durable cursor, no polling loss across restart) and create durable notifications
  3. stop cleanly on lifespan shutdown (use `threading.Event`; join with timeout)
- Expose test hooks on `app.state` (e.g. `process_reminders_once`, `process_subscriptions_once`) or callable functions that accept an injected `now` and fake harness map. Tests must be deterministic without waiting on real time.
- Event selection:
  - Always skip `HEARTBEAT` and healthy `STALL_CHECK` (reuse `is_noise_event` or equivalent); never spam heartbeats.
  - Meaningful categories:
    - **issue/urgent**: `STALLED`, `FAILED`, `NEEDS_HUMAN`, `AI_REVIEW_FINDINGS`, `NO_PROGRESS`, `ROUTE_HEALTH_PERSIST_FAILED`, `SILENT_ROUTE` (and `CANCELLED`/`CANCEL_REQUESTED` as appropriate)
    - **terminal/milestone**: `DONE`, `FAILED`, `CANCELLED`, `NEEDS_HUMAN`, `REVIEWED`, `AI_REVIEW_APPROVED`, `AI_REVIEW_FALLBACK`
    - **progress**: `JOB_STARTED`, `ATTEMPT_STARTED`, `COMMIT`, `LOOP_STEERED`, `NUDGED`, `RESTARTED`, `FALLTHROUGH_AFTER_STALL`, etc.
  - Default subscription event list should cover starts, commits, issues, terminal states, review findings/approval; caller can override with `events`.
  - Issues and terminal events deliver immediately (use `urgent_delivery`/`delivery` as configured).
  - Progress events are throttled/digested: at most one digest notification per `digest_interval_s` (coalesce multiple events into one concise summary; flush pending digest on terminal or when due). A simple durable approach is a pending notification row with `due_at=now+digest_interval_s` whose text is merged until sent. Do not send one message per heartbeat or each poll.
  - Message text must be concise and useful: prefix `[Curator]`, include job id, job title/kind if available, event type, current state, short detail (e.g. commit subject/sha, failure reason truncated), and avoid dumping full logs or secrets. Metadata carries structured identifiers.
  - Deduplicate: same subscription/job/event sequence must produce at most one delivery; restarts must resume from cursor without loss/duplication. If a subscription's target session no longer exists, record a failed delivery with error and retry/backoff; do not crash the scheduler.
- API errors from OpenCode should be caught per reminder so one bad target does not block other reminders or job event processing.

### 4. HTTP API (FastAPI, bearer-auth protected)

Add routes with validation, clear 4xx errors, and JSON shapes; keep existing routes unchanged.

Reminders:
- `POST /api/reminders` (201 or 202)
  - Required: `harness` (`opencode`/`pi`), `session_id`, `text`
  - Optional: `cwd`, `delivery` (default `queue`), `resume` (default true), `description`, `metadata`, `job_id`, `due_at` or `delay_s` (one required or default now; document), `repeat_s` (minimum e.g. 30 or 60), `repeat_until`, `expires_at`, `idempotency_key`, `requested_by`/`created_by`
  - If `idempotency_key` matches an existing reminder, return that existing reminder (don't duplicate).
  - Validate: text nonempty/length-bound; metadata must be a JSON object within bound; harness-delivery compatibility; repeat_until > due_at; reject unknown fields? (At least ignore or reject invalid types clearly.)
- `GET /api/reminders` — filters `status`, `harness`, `session_id`, `job_id`, `subscription_id`, `limit`; newest first; return `{count, reminders}` or list documented shape.
- `GET /api/reminders/{id}` — 404 if missing.
- `DELETE /api/reminders/{id}` — cancel pending/queued reminder; idempotently return cancelled state; define behavior for delivered/delivering (e.g. 409 or cancel request documented).
- Optional convenience `POST /api/jobs/{job_id}/reminders` (or similar) that accepts the same reminder fields and sets `job_id`; 404 if job missing.

Subscriptions:
- `POST /api/subscriptions` — create active subscription with fields above; validate `harness`, `session_id`, events list (known event names or allow any nonempty token? Prefer validate against known event names to catch typos), `digest_interval_s` range, delivery values; default `events` if omitted; `job_id` optional (null = all jobs; document).
- `GET /api/subscriptions` — filter `status`, `session_id`, `job_id`.
- `GET /api/subscriptions/{id}` — 404 if missing.
- `DELETE /api/subscriptions/{id}` — mark cancelled (stop future notifications); optionally `PATCH` for pause/resume if straightforward, but don't overbuild.
- Optional test/maintenance endpoint not necessary; do not add unauthenticated routes.

Keep validation and JSON parsing consistent with existing `optional_json_body`/error style. Do not log tokens.

### 5. CLI (nice-to-have, keep small)

If time permits, add a small CLI command (e.g. `python -m curator reminders ...` or `notify`) that calls the API or store for listing/creating reminders and subscriptions. It must not be required for the core acceptance tests; don't destabilize existing CLI commands.

### 6. Documentation

Update `docs/MODEL_CURATOR.md` (or create and link a focused doc if that is cleaner) with:
- curl examples for `POST /api/reminders`, `GET`, `DELETE`, and subscription create/list/delete
- OpenCode synthetic delivery semantics (`steer` vs `queue`, `resume`)
- PI phase-1 queued behavior and RPC follow-up limitation
- event types, default subscription behavior, throttling/no-heartbeat guarantee, durable/idempotent outbox
- security note (bearer auth, bounded text, no secrets, workers never push directly)
- pointer to the new tests

## Acceptance criteria / tests

All existing tests must continue to pass. Add focused tests, using tmp SQLite and fake/injected harnesses (no real network, OpenCode CLI, PI process, or filesystem session writes):

1. **Migration / store**
   - `_migration_009` applies to a fresh DB and to a DB already migrated through 008; tables/indexes exist; `_MIGRATIONS` ordering is correct.
   - Reminder create/get/list/cancel; idempotency key dedupes; bounds/validation; due claim is atomic (two claim calls never return same row); recurring reminder schedules next occurrence with distinct delivery ids; failures backoff and eventually mark failed.
   - Subscription create/list/delete; durable cursor advances; same job event processed twice creates only one notification/dedupe key.
2. **OpenCode adapter**
   - `api_post` with no body still invokes exact old argv.
   - `api_post(..., body={...})` passes compact JSON as `--data` argument (assert argv, no shell).
   - Synthetic message path URL-encodes session id and includes expected body fields; `follow_up` maps to OpenCode `queue`; `id` deterministic for one-shot/retry/repeat; errors propagate in a controllable way.
3. **Scheduler**
   - Due OpenCode reminder delivered once via fake harness with expected `text`, `description`, `metadata`, delivery/resume/cwd; row marked delivered.
   - Concurrent/second tick does not deliver again; retry after failure uses backoff; max attempts marks failed.
   - PI reminder transitions to queued without spawning PI or touching session JSONL; list API exposes it.
   - Shutdown stops reminder thread; disabled env/0 poll leaves no thread.
4. **Subscriptions / outbox**
   - Meaningful job events enqueue notifications for active subscriptions; heartbeat/healthy STALL_CHECK skipped; event type filter honored; null job filter covers all jobs; specific job filter excludes others.
   - Issue/terminal delivered immediately with urgent/steer semantics; multiple progress events coalesced into one digest within interval; no per-event spam; terminal flushes pending digest; text includes job id/event summary and metadata is structured.
   - Durable replay/restart doesn't duplicate; failed delivery records error/backoff without blocking other jobs/subscriptions.
5. **HTTP API**
   - TestClient: auth required (401 without token) for every new route; create/list/get/delete reminders and subscriptions; 404/422 validation cases; idempotency duplicate POST; OpenCode/PI acceptance; existing `/health`, `/api/jobs` tests unaffected.
6. **Docs / style**
   - `pytest -q` (at least `tests/test_curator_*.py`, ideally full suite) passes; run `ruff check` if configured/available and fix introduced issues.
   - Update docs as above.

## Implementation notes / pitfalls

- SQLite connections are per-thread; scheduler must use the store's thread-local connection patterns and transactions rather than sharing a connection across threads.
- Don't block the reminder loop on slow OpenCode CLI calls for long; claim in small batches and catch per-row errors. `api_post` timeout is 60s; scheduler stop event should not hang shutdown (daemons + bounded join).
- Preserve `CURATOR_SWEEP_S` behavior; reminders are a separate, fast-poll thread, not folded into the 6-hour sweep.
- Avoid adding any secret/token to reminder metadata/logs; never print tokens or full environment.
- Keep the diff focused on Alpaca repo files; do not touch SharedLLM or any other worktree.
- Report back with: summary of changes, files changed, exact tests run and results, any known limitations (especially PI live delivery), and the local commit SHA.

## Deliverable

Commit the implementation locally on branch `main` in the assigned worktree (do not push), then write the standard Curator JSON report to `.curator-reports/<job_id>.json` summarizing what was built, test results, and limitations.
