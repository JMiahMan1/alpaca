# Curator: capacity-aware dispatch fallback + full capable-model recheck

## Objective

Never leave a job sitting in `queued` behind one provider/model group while any other eligible free route/model — including capable local models — has capacity. Only queue a job when **no capable model anywhere** (remote or local) is available, and before queueing perform **one final fresh recheck of all capable models**. Explicit `requested_model` remains a preference, not a hard capacity pin.

Baseline: Alpaca `main` at `4c56bc0` in the assigned worktree. Read the code first; keep changes scoped; commit locally; do not push. All tests must run cleanly; preserve existing API/job behavior outside these changes.

## Current behavior / root cause

- `curator/server.py` `classify_job(curator, request)` returns `(is_local, group)`:
  - For an explicit model, it looks up the matching route and uses that route's `concurrency_group` (e.g. qwen4 -> `account:nvidia`) as the job's fixed dispatcher gate group.
  - `JobDispatcher.submit` stores that single `group` on the `QueueEntry`; the dispatcher refuses to start the job while that group is at capacity, even when other provider groups or local models are free.
  - `model=None` / dev jobs get an empty group and are not gated to one pool; the router/policy already select free routes and `Router.acquire` marks unavailable routes `skipped_capacity`, trying the next candidate.
- `curator/server.py` `resume_interrupted()` also reclassifies queued/running jobs from `requested_model`.
- `curator/router.py` already has per-job fallthrough (`skipped_capacity`, transport/throttle/cooldown fallback, `MAX_ROUTE_CHANGES_PER_JOB`, `MAX_ATTEMPTS_PER_JOB`, `JOB_TIME_BUDGET_S`, lease acquire per route/provider group). But the dispatcher gate prevents a job from ever reaching this fallback if its requested provider group is full.
- `curator/policy.py` has privacy/hosted filters, free-only guard, health/deny/tombstone filters, capability floor (`weak/small/local` excluded for substantive kinds unless `small_fix`), ranking with `requested_native_id` first then free routes then paid. Local routes must be usable as fallback where eligible and capable; privacy=private must remain local-only; never silently use paid routes.

## Requirements

### 1. Capacity-aware multi-group dispatch

- Stop using a single fixed provider group as a hard gate when an explicit model is merely preferred.
- For each job ready to run, determine the set of **eligible** free routes/models across all providers and local routes using existing policy/privacy/health/capability filters, with the requested model/route ranked first when available.
- A job may start if **any** eligible route's provider/capacity group has a free lease slot (respecting per-worktree lock and local GPU cap1). Prefer the requested route when its group has capacity; otherwise fall back to the next eligible free route (hosted or local) with capacity.
- If no eligible route/group has capacity, keep the job queued (or put it back into queued/waiting state), re-evaluate when leases release/capacity changes, and avoid pinning it to only the originally requested model's group.
- Ensure a job that starts does not fail merely because all currently tried routes were `skipped_capacity`; if all eligible routes are temporarily capacity-blocked during dispatch/runner startup, return it to the queued/waiting pool rather than marking failed. Distinguish "no eligible/capable route exists at all" from "all eligible routes are full".
- Preserve `requested_model`/`requested_native_id` semantics as preferred first candidate; record the actual model/route used in attempts/events/reports so jobs are never misattributed.
- Preserve privacy rules:
  - `privacy=private` remains local-only (and still must satisfy capability floor).
  - `privacy=dev` may use hosted or local; weak/small models remain excluded by capability floor unless existing `small_fix` rules allow them; explicit requested model keeps existing initial-attempt behavior.
- preserve free-only/paid guard, cooldown/throttle/groups, worktree lock, provider concurrency caps, and existing tests.

### 2. One extra recheck of all capable models before queueing

When dispatch/routing finds no remote/hosted capable model currently available (e.g., all remote groups are full, unhealthy, or appear unavailable), perform **one fresh availability recheck of all capable models/routes**, including local models, before leaving the job queued/declaring none available:

- Re-evaluate provider/catalog/route health/probe/capacity lease state for all capable routes in the same job's constraints (respect privacy/free/capability/tool eligibility).
- Use existing refresh/probe/health mechanisms where possible; keep it bounded and avoid storming providers or spending excessive time/probes per attempt; add throttling/cooldowns if needed and log a structured event/result (e.g. `CAPABLE_MODEL_RECHECK`).
- If the recheck finds a newly usable route/slot (remote or local), run the job on it.
- Only queue/wait if the recheck still finds no capable available route; recheck result should be observable in events/status and explain why (all capacity full vs no eligible route).
- Tests must inject/mock route/catalog/probe/lease states; no real network calls.

### 3. Tests / docs

Add focused tests (tmp SQLite/fake harnesses/routers) covering:

1. Explicit model whose group is full, but another free hosted route/group has capacity -> job starts on fallback (actual model recorded, requested model preferred only when free).
2. Explicit model whose group is free -> requested model still selected first.
3. All remote groups full but a capable local route is free -> job runs on local (for allowed privacy); local GPU cap1 respected; weak/incapable local model still excluded by capability floor.
4. `privacy=private` never uses hosted fallback; `privacy=dev` can fallback across providers and local.
5. All eligible groups full -> job remains queued (not failed, not pinned only to requested group); releasing any group lease causes it to start.
6. Router/runner all-candidates `skipped_capacity` -> job returns to queued/waiting instead of terminal failure; no leaked leases/pending entries.
7. No remote model appears available -> recheck refreshes/evaluates all capable models once including local, then starts if one becomes available; if still none, stays queued with recheck recorded. Verify recheck bounded/deduplicated/no probe storm.
8. Existing policy/router/scheduler/server/reconcile tests still pass; add docs (e.g. `docs/MODEL_CURATOR.md`) explaining capacity fallback and recheck behavior.

## Constraints / deliverable

- No local image builds; do not touch deployment scripts or run deployments. Do not include secrets or real personal data.
- Run targeted and relevant full tests, `ruff check` touched Python, `bash scripts/check_no_dashes.sh`.
- Commit locally and write the standard Curator JSON report with files changed, exact tests/results, checklist evidence, remaining issues; do not push.
