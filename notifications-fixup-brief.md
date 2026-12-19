# Curator Notifications fixup: subscription cursor, default filter, digest bounds, crash recovery, dedupe

## Context

The previous job on this worktree (`job_84739792e45c424a`) implemented Alpaca Curator session notifications (reminders + job subscriptions/outbox) in commits `a968d35` (feature) and `1419979` (brief), based on `d02b4dc`. Review confirmed the architecture and tests are a good base (58 tests passed, ruff clean, no-dashes clean), but found the following defects that must be fixed before this feature can be integrated and deployed.

Work only in `/app/data/curator/worktrees/alpaca-curator-notifications`; do not touch other worktrees or restart containers. Keep existing API/behavior compatibility except where these fixes require changes. Commit locally when done; do not push.

## Required fixes

### 1. HIGH: new subscriptions must not replay historical job events

**Problem:** `Store.create_subscription` creates rows with `last_event_rowid=0` (or equivalent). `Notifier._process_subscription` then reads `events_since_rowid(0)`, so every new subscription immediately floods the target session with every historical event from old jobs (up to 500 per tick). Docs say subscriptions should only receive events after they are created.

**Fix:**
- At subscription creation, atomically capture the current high-water mark of `job_events` (e.g. `MAX(rowid)` or the existing event cursor column) and store that as the subscription's initial `last_event_rowid`/cursor inside the same transaction that inserts the subscription.
- Add/adjust tests:
  - Seed several historical job events before creating a subscription; create the subscription; process subscriptions once → no notifications for those historical events.
  - Append a new event after subscription creation; process → exactly one notification for the new event.
  - Preserve correct behavior for explicit event filters and multiple jobs.
- Update the existing `test_subscription_crud_and_cursor` (currently asserts `last_event_rowid == 0`) to assert the new high-water behavior.

### 2. HIGH: use `DEFAULT_SUBSCRIPTION_EVENTS` when `events` is omitted

**Problem:** `curator/notifier.py` defines `DEFAULT_SUBSCRIPTION_EVENTS`, but `_process_subscription` does `wanted = sub.get("events")` and only filters when `wanted is not None`. When a subscription omits `events`, it delivers every non-noise event (including `ROUTES_DEMOTED`, `NO_PROGRESS`? whatever else exists, and unknown event types) immediately, contradicting the docs and allowing unexpected spam.

**Fix:**
- When `sub["events"] is None` (or stored JSON null/empty as currently parsed), use `DEFAULT_SUBSCRIPTION_EVENTS` as the allowed/selected event set rather than treating it as "all events".
- Keep explicit `events` lists working as before; ensure an explicit list can include a non-default event (e.g. `ROUTES_DEMOTED`) and it is delivered.
- Ensure `HEARTBEAT` and healthy `STALL_CHECK` remain suppressed even if someone explicitly lists them (or document/enforce noise filter first).
- Add tests covering:
  - default subscription skips non-default event types but delivers starts/commits/issues/terminals/review events included in `DEFAULT_SUBSCRIPTION_EVENTS`
  - explicit `events` list overrides the default
  - unknown event types are not delivered by default

### 3. MEDIUM: digest truncation must preserve the newest lines

**Problem:** `Store.append_to_digest` computes the length budget with `sum(len(item) + 1 for item in body[1:])`, omitting `body[0]`, and later applies `[:MAX_REMINDER_TEXT_CHARS]`. This can truncate the newest/trailing line (especially with a long header) instead of dropping the oldest lines, so terminal/important progress text can be cut off.

**Fix:**
- Implement deterministic bounded text construction that:
  - always preserves a concise header and the newest line(s),
  - drops oldest entries first when over the bound,
  - never leaves a truncated partial newest line,
  - respects `MAX_REMINDER_TEXT_CHARS` exactly.
- If the newest single line is longer than the remaining budget, truncate that line safely with an ellipsis while keeping it present/readable.
- Add regression tests with a long header and multiple long lines; assert the newest (e.g. terminal) line is fully preserved, oldest are dropped, and total length <= bound.

### 4. MEDIUM: recover rows stuck in `delivering` after crash/restart

**Problem:** `claim_due_reminders` sets status to `delivering` and increments attempts; there is no stale-claim recovery. If the process crashes or is killed after claiming but before marking delivered/failed, the reminder/subscription notification remains `delivering` forever and is never retried.

**Fix:**
- Add stale-claim recovery in the claim/recovery path:
  - track a claim timestamp (`updated_at`/existing timestamp or add a column if needed);
  - on each processing tick (or before claiming), find `delivering` rows whose claim is older than a safe threshold (greater than the delivery timeout, e.g. > 120 seconds or configurable) and recover them:
    - if attempts remain under max, return to `pending` with backoff/next attempt so they can be retried (idempotency via OpenCode synthetic `id` should prevent duplicate delivery semantics where possible);
    - if attempts exhausted, mark `failed` with a clear last_error.
  - Ensure recovery does not steal a live in-flight claim in normal operation (tests can inject a synthetic old timestamp; use a threshold longer than API timeout).
- Add tests simulating a crash (row manually set to `delivering` with old timestamp) → recovery retries when attempts remain, and marks failed when attempts exhausted; normal fresh claim is not immediately recovered.

### 5. MEDIUM: prevent progress digest replay duplicates

**Problem:** Immediate notifications dedupe via `idempotency_key` like `sub:<sub_id>:<job_id>:<sequence>`, but progress digest updates have no per-event dedupe/receipt. If the process crashes after updating/creating a digest reminder but before advancing the subscription cursor, the same event will be processed again on restart and append duplicate lines (or create a duplicate digest).

**Fix:**
- Make event → notification/digest processing durably idempotent. Options include an event receipt/dedupe table keyed by `(subscription_id, job_id, event_sequence)` (or event rowid) recording events already applied to a digest, or an equivalent JSON/row mechanism. Update cursor and receipt in the same transaction as digest mutation where possible.
- Tests:
  - process a progress event (creates/updates digest), then rewind the subscription cursor or simulate crash before cursor commit; replay the same event → digest text does not duplicate and no duplicate notification is created.
  - process the same job event twice via `process_subscriptions_once` → exactly one logical outcome.
- If schema changes are needed, add migration `_migration_010` (registered in `_MIGRATIONS`) rather than rewriting `_migration_009`; migrations must work on both fresh DBs and DBs already at 009. If no schema change is needed, document how idempotence is achieved.

## Optional/minor improvements (do if low-risk)

- Mirror HTTP validation bounds/event-name validation at the store layer where reasonable (e.g. `repeat_s` minimum, `repeat_until` ordering, event names), without rejecting any currently valid API request.
- Clear `last_error` when a recurring reminder successfully reschedules / on successful delivery.
- Review related error paths for cursor loss/skip: ensure a failed delivery does not advance/skip events permanently, and that one broken subscription/reminder cannot block others.
- Update `docs/MODEL_CURATOR.md` if behavior/clarifications changed (especially default event set, new-subscription cursor semantics, stale recovery/idempotency).

## Verification / acceptance

- Run at least:
  - `python -m pytest tests/test_curator_notifier.py tests/test_curator_notifications_api.py tests/test_curator_store.py tests/test_curator_server.py tests/test_curator_harness.py -q`
  - `ruff check curator/`
  - `bash scripts/check_no_dashes.sh`
- Run the full notifier suite or full relevant suite; report any pre-existing failures separately. Do not regress existing tests; update tests that asserted old buggy behavior.
- Add tests for every item above, including the explicit regression scenarios described.
- Commit your changes locally with a clear message. Do not push, do not change other worktrees, do not restart/rebuild the Curator container. Write the Curator JSON report (including commit SHA, tests run/results, and any remaining issues) when done.
