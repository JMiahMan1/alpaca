# Model Curator and Composer Design

Status: proposed design, revised 2026-12-02 after a day of running free models by hand. This document does not implement the service or change the existing benchmark and inference behavior.

## 1. Purpose and fixed decisions

Alpaca will host a model curator and a supervised composer for coding and research harnesses. The curator discovers local and hosted models, measures their availability and capability, and selects a route. The composer turns a request into small briefs, dispatches one worker per worktree, watches real progress, reviews the result, and gates merging and deployment.

The fixed decisions are:

- The control plane lives in Alpaca. It reuses `online_providers.py`, the local model catalog and OpenAI-compatible proxy in `alpaca-proxy.py`, benchmark results from `llm_benchmark_suite.py` and the other suites, and the dashboard's What's New plugin.
- SharedLLM and Jarvis are consumers only. Their integration is restricted to `alpaca/local-only`; they do not gain access to hosted-provider credentials or the composer control API.
- Deterministic policy and scoring choose models. A local Bonsai or Qwen model may classify a task into validated metadata, but cannot select a provider, spend money, weaken privacy, or override a constraint.
- The strongest eligible model may compose and review development work. Private work may be composed only by a local model. No private prompt, repository, image, diff, or review is sent to a hosted model.
- Free routes come first. Every eligible free provider must be checked before a paid route. A weaker free model that can still answer is available and must not be skipped merely because a paid model is stronger.
- Human approval is required for paid spend, push, and deployment. Local merges also require approval by default. An approval is bound to the exact job, diff, route, cost ceiling, and expiration time.

### 1.1 Non-goals

- This is not another agent harness and does not replace OpenCode, Cline, PI, agy, or Claude Code.
- It does not infer that a repository is safe to upload. Repository privacy is an explicit, persistent owner setting.
- It does not treat a process exit code, a model's claim of success, or a tiny probe as proof that a long job succeeded.
- It does not upload job outcomes or private benchmark content to public leaderboards.
- It does not let a model execute arbitrary merge, deployment, or host shell commands.

## 2. Architecture

Add an optional `alpaca-curator` process in this repository, listening on `127.0.0.1:11436` by default. It is separate from the inference proxy and the web benchmark runner so that a stuck harness, a dashboard restart, or a model swap cannot corrupt routing state. Phase 1 runs the same package on the host, where it can manage existing worktrees and native CLIs. A later compose service uses explicit allowlisted development-worktree mounts.

```text
OpenCode / Cline / PI / agy / Claude Code / SharedLLM
                         |
                    curator API
                         |
       +-----------------+------------------+
       |                 |                  |
  task metadata     policy engine      job supervisor
       |                 |                  |
  local classifier   deterministic     briefs, sessions,
  (optional)         scorer and router  reviews, CI watchers
                         |
             +-----------+------------+
             |                        |
       local model adapter       hosted adapters
             |                        |
      alpaca-proxy:11434        online_providers.py
             |                        |
      llama.cpp engines         provider APIs or native CLIs
```

Proposed package boundaries are deliberately small:

| Module | Responsibility |
|---|---|
| `curator/catalog.py` | Merge OpenCode, `online_providers.py`, and local `/api/tags` discovery without losing exact native model IDs. |
| `curator/provider_status.py` | Provider registry: what each provider exposes as an API, header, or probe-only signal; credential and organization records; quota and reset snapshots. |
| `curator/probes.py` | Scheduled synthetic text and tool-call probes, error classification, reset times, and learned concurrency. |
| `curator/scoring.py` | Versioned capability observations, normalization, decay, confidence, and deterministic ranking. |
| `curator/policy.py` | Privacy, free-first, paid approval, cost, account bans, modality, and context filters. |
| `curator/router.py` | Per-call and per-job attempts, same-model transport retries, stall restarts, fallback, and provider leases. |
| `curator/scheduler.py` | Priority lanes, per-provider concurrency caps, strength-ordered candidate picks, focus mode, and exact job-identity gating. |
| `curator/sessions.py` | Harness session enumeration, interruption by session ID, stall diagnosis, the cleanup sweep, and supervisor action logging. |
| `curator/supervisor.py` | Worktree ownership, native harness sessions, progress events, completion verification, and send-backs. |
| `curator/composer.py` | Brief and phase generation, review gate, and approval-bound lifecycle transitions. |
| `curator/store.py` | SQLite migrations, transactions, retention, and sanitized event persistence. |
| `curator/api.py` | Curate, OpenAI-compatible, Anthropic-compatible, MCP, job, and read-only dashboard APIs. |

### 2.1 Running as an Alpaca service

The curator runs as the `alpaca-curator` compose service (`Dockerfile.curator`, `python -m curator serve`). It is published on the host loopback only (`127.0.0.1:11436`); `alpaca-web` reaches it by name (`CURATOR_URL=http://alpaca-curator:11436`) and relays a fixed allowlist of calls under `/api/curator/*` for the dashboard's Curator tab, behind the dashboard's own auth. Setting `CURATOR_TOKEN` in `.env` makes every endpoint except `/health` require `Authorization: Bearer <token>`; `alpaca-web` forwards it. The `curator/` package and `online_providers.py` are bind-mounted, so a pull plus a restart picks up changes. The store is `data/curator/curator.db`, shared with the CLI.

| Method and path | Purpose |
|---|---|
| `GET /health` | Liveness, version, whether a token is required, store path, and the review backlog (`awaiting_review_count`, `oldest_unreviewed_age_s`). |
| `GET /api/routes` | The persisted catalog. |
| `GET /api/route-health` | Sanitized text and tool-call probe state per route, with reset time. |
| `GET /api/provider-status` | Per-provider route and probe health, registered accounts (redacted, never a key value), and vision caveats. |
| `GET /api/models/ratings?period=7|30|all&kind=all|writer|reviewer|fastest|allround` | Read-only model ratings over a period: output tokens per second, median time to finish a job, finished jobs, share of work accepted without fixes (accuracy), share finished with all checks passing (completeness), confirmed reviewer findings, and an all-round score, plus the best writer, reviewer, fastest, and all-round model. One query per table, not one per model. Unknown values are ``unknown``, never zero. Models with fewer than `MIN_JOBS_TO_WIN` finished jobs are listed but cannot win. |
| `POST /api/catalog/refresh` | Rediscover OpenCode, online-provider, and local routes. |
| `POST /api/curate` | A ranked selection for a `Constraints` body; unknown fields are rejected. An optional `lane` is echoed back, never ranked on. Never launches a harness or spends. |
| `POST /api/routes/{route_id}/probe` | Probe one route now. Optional body `{"tier": "text"|"tool_call"|"both"}` (default `tool_call`); 404 for an unknown route, 503 when no probe runner or harness is configured. Returns the refreshed, redacted health row. |
| `POST /api/probes/run` | Probe a bounded batch of routes now (unprobed and stale free routes first, at most 3 at a time, `limit` clamped 1..25). Returns `{probed, results, skipped}`. |
| `POST /api/jobs` | Run a brief on free models in the background (202); see below. |
| `GET /api/jobs`, `GET /api/jobs/{id}` | Jobs and one job. |
| `POST /api/jobs/{id}/review` | Record a review verdict (`decision`, `note`); rounds and the `REVIEWED` event accumulate. |
| `GET /api/jobs/{id}/events?after=<sequence>&limit=<n>&hide_heartbeats=<bool>` | Persisted job events, including `THROTTLE_ROTATE`. `hide_heartbeats` drops routine heartbeat and healthy stall-check ticks; the reply carries `next_after`, `total_events`, and `omitted_heartbeats`. |
| `GET /api/reviews?state=waiting&limit=50` | List reviews needing human attention. State can be `waiting` (default) or `all`. |
| `GET /api/jobs/{id}/diff?base=&head=&context=3` | Get diff between base and head with base/head SHAs, commits, file list, totals, and uncommitted flag. |
| `GET /api/jobs/{id}/diff/file?path=<path>&base=&head=&context=3&from_hunk=0` | Get one changed file's diff with structured hunks; pages at 5000 lines with `too_large` and `next_hunk`. |
| `GET /api/jobs/{id}/diff/lines?path=<path>&side=old|new&start=<n>&end=<m>` | Read lines from the old or new side of a changed file, at most 200 lines. |
| `GET /api/jobs/{id}/comments?draft=<bool>&verdict_ref=<id>&limit=200` | Get comments (AI findings and human comments) for a job. |
| `POST /api/jobs/{id}/comments` | Post a draft comment. Body: `author_kind`, `path` (empty for general), `side`, `line`, `start_line`, `end_line`, `body`, `author`, `severity`, `head_sha`, `suggestion`. |
| `PATCH /api/comments/{id}` | Update a draft comment. Body: `body`, `resolved` (finalized comments accept only `resolved`). |
| `DELETE /api/comments/{id}` | Delete a draft comment. |
| `POST /api/jobs/{id}/verdict` | Submit verdict: `approve`, `send_back`, `disapprove`, `comment`. Body: `verdict`, `body`, `head_sha`, `author`, `idempotency_key`. |
| `GET /api/jobs/{id}/file?path=<path>&ref=HEAD` | Get tracked UTF-8 text file content from the job's branch (1 MB limit). |
| `POST /api/jobs/{id}/edits` | Commit multiple file edits as one commit. Body: `files` (`path`, `content`, `blob_sha`, `new_path`), `message`, `head_sha`, `author`, `idempotency_key`. |

`POST /api/jobs` is the HTTP form of `python -m curator run`: OpenCode runs the brief with `--auto` in the given worktree, on free models only, and the supervisor rotates to another provider when one throttles, continuing the same session. The body takes `worktree` and exactly one of `brief` (the brief text, saved under `data/curator/briefs/`) or `brief_path` (a file inside the worktree), plus the optional `kind`, `lane`, `priority`, `privacy` (`private` means local models only; `dev` allows free hosted ones), `model`, `min_context`, `needs_vision`, `small_fix`, `owner_scope`, and `requested_by`. `free_only`, `allow_paid`, and `max_cost_microusd` are refused: a paid run stays a deliberate CLI call. A job's worktree must sit under one of the `CURATOR_WORKTREE_ROOTS` directories (`os.pathsep`-separated); with none set the endpoint answers 403. In the container the default root is `/app/data/curator/worktrees` (the host's `data/curator/worktrees`); mount another directory and add it to the variable to run jobs elsewhere. Jobs run in parallel when their capacity gates allow: one job per worktree, local (GPU) jobs one at a time, and online jobs bounded by their provider account's capacity. A submitted job waits in state `queued` (never a fake `running`) until a worker starts it, then flips to `running` atomically; `jobs_ahead` in the reply counts submissions still ahead of it. Cancelling a queued job removes it from the queue so it never starts; a job killed by a restart is resumed as `queued`. `alpaca-web` does not relay job submission, because its LAN clients need no login and a job runs an agent with `--auto`; call the service on the host loopback:

```bash
curl -s -X POST http://127.0.0.1:11436/api/jobs \
  -H "Authorization: Bearer $CURATOR_TOKEN" -H 'Content-Type: application/json' \
  -d '{"worktree": "/app/data/curator/worktrees/myrepo", "brief": "Fix the failing tests.", "privacy": "dev"}'
curl -s "http://127.0.0.1:11436/api/jobs/<job_id>/events?after=0" -H "Authorization: Bearer $CURATOR_TOKEN"
```

Review diffs compare a job head with `git merge-base <head> <upstream>` when the worktree's upstream branch is known, and fall back to the recorded job start commit when it is not. The same resolved base is used by the review list, diff, file diff, line reads, comment anchoring, and edit checks, and each response reports it as `base_kind` (`upstream` or `job_start`).

Code review API examples:

```bash
# List reviews awaiting human attention
# Returns: {"reviews": [...], "total": n}
# waiting = jobs in needs_human or awaiting_review that have commits
curl -s "http://127.0.0.1:11436/api/reviews?state=waiting&limit=50" \
  -H "Authorization: Bearer $CURATOR_TOKEN"

# Get the diff for a job
# Query params: base (hex SHA, default=merge base with main), head (hex SHA, default=branch head), context (default=3)
# Returns: {"job_id","title","brief","base_sha","head_sha","commits":[{"sha","subject","author","at"}],"files":[{"path","old_path","status":"added|modified|deleted|renamed|binary","additions","deletions","generated":bool,"too_large":bool}],"totals":{"files","additions","deletions"},"uncommitted":bool}
curl -s "http://127.0.0.1:11436/api/jobs/<job_id>/diff?base=&head=&context=3" \
  -H "Authorization: Bearer $CURATOR_TOKEN"

# Get diff for a single file
# Query params: path (required, must be in diff), base, head, context, from_hunk (for paging)
# Returns: {"path","old_path","status","hunks":[{"header","old_start","old_lines","new_start","new_lines","lines":[{"type":"context|add|del","old":int|null,"new":int|null,"text"}]}],"too_large":bool,"binary":bool,"next_hunk":int|null}
curl -s "http://127.0.0.1:11436/api/jobs/<job_id>/diff/file?path=src/main.py&base=&head=&context=3" \
  -H "Authorization: Bearer $CURATOR_TOKEN"

# Expand context lines around a range
# Query params: path (required), side=old|new (required), start (line number), end (line number)
# Returns: {"lines":[{"n","text"}]} - at most 200 lines, changed files only
curl -s "http://127.0.0.1:11436/api/jobs/<job_id>/diff/lines?path=src/main.py&side=new&start=10&end=20" \
  -H "Authorization: Bearer $CURATOR_TOKEN"

# Get comments for a job
# Query params: draft (bool), verdict_ref, limit
# Returns: {"comments":[{"id","path","side":"old|new","line","start_line","body","author","author_kind":"person|ai","severity":"high|medium|low|null","head_sha","outdated":bool,"resolved":bool,"created_at"}]}
curl -s "http://127.0.0.1:11436/api/jobs/<job_id>/comments?draft=true&limit=200" \
  -H "Authorization: Bearer $CURATOR_TOKEN"

# Post a draft comment (path empty = general comment, line/start_line optional)
# Body: {"author_kind":"person|ai","path":"","side":"new","line":10,"start_line":10,"end_line":15,"body":"...","author":"name","severity":"medium","head_sha":"...","suggestion":"..."}
# Returns: 201 with comment including "draft": true
curl -s -X POST "http://127.0.0.1:11436/api/jobs/<job_id>/comments" \
  -H "Authorization: Bearer $CURATOR_TOKEN" -H 'Content-Type: application/json' \
  -d '{"author_kind": "person", "path": "src/main.py", "side": "new", "line": 10, "start_line": 10, "end_line": 15, "body": "Consider using a more efficient algorithm here", "author": "reviewer1", "severity": "medium", "head_sha": "abc123..."}'

# Update a draft comment (or resolved on finalized)
# Body: {"body"?, "side"?, "line"?, "start_line"?, "end_line"?, "author"?, "severity"?, "resolved"?, "suggestion"?, "draft"?}
curl -s -X PATCH "http://127.0.0.1:11436/api/comments/<comment_id>" \
  -H "Authorization: Bearer $CURATOR_TOKEN" -H 'Content-Type: application/json' \
  -d '{"body": "Updated comment text"}'

# Delete a draft comment
curl -s -X DELETE "http://127.0.0.1:11436/api/comments/<comment_id>" \
  -H "Authorization: Bearer $CURATOR_TOKEN"

# Submit a verdict (approve, send_back, disapprove, comment)
# Body: {"verdict":"approve|send_back|disapprove|comment","body":"...","head_sha":"...","author":"...","idempotency_key":"..."}
# head_sha must equal current branch head, else 409 {"error":"stale","head_sha":<now>}
# approve: decision=accepted, state=done
# send_back: decision=accepted_with_fixes, state=queued (re-queues with fixup brief containing original brief + body + unresolved comments)
# disapprove: decision=rejected, state=rejected (requires body)
# comment: publishes drafts, changes no state (no reviews row, no state change)
# Same idempotency_key returns first answer
curl -s -X POST "http://127.0.0.1:11436/api/jobs/<job_id>/verdict" \
  -H "Authorization: Bearer $CURATOR_TOKEN" -H 'Content-Type: application/json' \
  -d '{"verdict": "send_back", "body": "Please fix the error handling", "head_sha": "abc123...", "author": "reviewer1", "idempotency_key": "verdict-1"}'

# Get file content from the job's branch
# Query params: path (required), ref (commit SHA or HEAD, default=HEAD)
# Returns: {"path","content","blob_sha","head_sha","eol","final_newline","size"}
# 1 MB limit (413), UTF-8 only (415), tracked file only
curl -s "http://127.0.0.1:11436/api/jobs/<job_id>/file?path=src/main.py&ref=HEAD" \
  -H "Authorization: Bearer $CURATOR_TOKEN"

# Commit multiple file edits as one commit
# Body: {"files":[{"path":"src/main.py","content":"print(\"fixed\")\n"|null,"blob_sha":"...|null","new_path":"?"}],"message":"Fix error handling","head_sha":"...","author":"reviewer1","idempotency_key":"..."}
# content=null deletes file; blob_sha=null creates new file
# All files in ONE commit or none
# 409 stale if head_sha or any blob_sha moved (returns current values)
# 409 running if job is running; 409 uncommitted if job has uncommitted work in same file
# Returns: {"head_sha","commit","files_changed":[{"path","action"|"new_path"}],"warnings":[{"path","line","text"}]}
curl -s -X POST "http://127.0.0.1:11436/api/jobs/<job_id>/edits" \
  -H "Authorization: Bearer $CURATOR_TOKEN" -H 'Content-Type: application/json' \
  -d '{"files": [{"path": "src/main.py", "content": "print(\"fixed\")\n", "blob_sha": "abc123..."}], "message": "Fix error handling", "head_sha": "abc123...", "author": "reviewer1", "idempotency_key": "edit-1"}'
```

### 2.2 Work done

`GET /api/work?by=hour|day|week&from=&to=&tz=&project=` answers with one row for each hour, day or week, the totals and the
change against the period before. `GET /api/work/finished` lists the finished features, newest first.

- A feature counts once, in the period of its last accepting verdict, however many jobs and rounds it took.
- Lines, files and commits are saved when a job is accepted, before its folder is cleaned up. Older jobs are filled in
  step by step; where that is no longer possible the number is unknown, never 0. Commits that came from the main
  branch do not count.
- Model hours are the time the attempts really ran. A restart ends the attempts it cut off at the last thing their job
  recorded.
- The project is the repository, not the folder of the job. `POST /api/jobs` takes `plan_item`, the heading of the plan
  the job belongs to.

These modules replace seven hand-written scripts: `oc_free_run.sh`, `queue_run.sh`, `lane.sh`, `provider_status.py`, `stallwatch.sh`, `ocmon.sh`, and `watch_mission.sh`, plus the ad-hoc session cleanup. Section 14 maps each script and each operating lesson to the component that owns it and the test that proves it. The scripts are the acceptance specification, not an implementation shortcut: where they encode a behaviour that cost time or money, the curator must reproduce the fixed behaviour and its regression test.

There are two routing planes because an agent CLI is not necessarily an OpenAI chat endpoint:

1. The agent-job plane invokes a native harness with a brief and supports CLI-only free models. This is the plane needed to replace `oc_free_run.sh`.
2. The per-call plane exposes OpenAI-compatible chat and Anthropic-compatible messages only through adapters that preserve the requested features. A CLI-only route is not advertised as supporting raw streaming tools unless its adapter really does so. The OpenCode plugin can instead use a curator selection with the native provider route.

Local calls always go through the existing proxy, preserving router IDs with `--`, engine selection, model profiles, slot management, and GPU placement. The curator never reindexes models, edits `models.ini`, or moves a non-vision model between CPU and GPU.

## 3. Catalog and live probes

### 3.1 Identity and discovery

A canonical model describes capability, while a route describes one way to reach it. For example, the same model on two hosted providers shares capability observations only after an exact version match, but has separate price, quota, health, and concurrency state.

Each route records:

- An opaque route ID, adapter type, provider, exact native model ID, and display name.
- Canonical model family, version or snapshot, revision, and a manually reviewed alias mapping when names differ.
- Input modalities, output modalities, tool support, streaming support, structured-output support, and API access type.
- Context and maximum output tokens, with `reported`, `measured`, or `unknown` provenance. Unknown never means unlimited.
- Free or paid status, input and output USD per million tokens, price source, and price observation time.
- Quota group, concurrency group, privacy class, enabled state, and explicit deny rules.
- Latest probe state and independent long-job outcome state.

Discovery runs every six hours and on an authenticated manual refresh. It unions:

- Every model returned by the native OpenCode catalog, including providers reachable only through OpenCode.
- Every configured adapter in `online_providers.py`, including direct HTTP providers and supported agent CLIs.
- Local models from the proxy and exact live context data from the selected llama.cpp engine.

A disappeared route is tombstoned, not deleted. Historical scores and job evidence remain reproducible. Fuzzy name similarity cannot merge routes or inherit a leaderboard score.

OpenCode providers whose baseURL points at a machine on the local network (loopback, private/LAN IP, `.local`/`.lan`/`.internal`, `host.docker.internal`) are excluded from discovery by default: the curator never routes background jobs to the household's own servers. When a local bridge is deliberately a route (for example a guard proxy in front of an external hosted service), list its provider ID in `CURATOR_OPENCODE_ALLOW_PRIVATE_PROVIDERS`: comma-separated provider IDs, trimmed and case-insensitive, empty entries ignored, default empty. Example: `CURATOR_OPENCODE_ALLOW_PRIVATE_PROVIDERS=duckai` lets a provider with baseURL `http://172.18.0.1:18081/v1` be discovered as `duckai/gpt-6-luna` and probed like any other OpenCode route. Providers in `CURATOR_OPENCODE_SKIP_PROVIDERS` stay skipped even when also allowlisted (skip wins), and only the listed providers get through: every other private/LAN provider remains excluded. An allowed local bridge may still reach an external hosted service behind it, so its routes keep the `hosted` privacy class: they are never eligible for `privacy: private` jobs, only for dev/hosted policy jobs.

### 3.2 Probe schedule and method

Discovery and public metadata refresh are cheap and run every six hours. Public leaderboard imports run daily. Active free routes get a tiny completion probe at most every 15 minutes, staggered and subject to provider concurrency; idle routes are checked at most every six hours. A route with a known quota reset sleeps until that reset rather than consuming requests. Paid completion probes are disabled unless a human has approved that specific spend.

A CLI probe uses the equivalent of `--auto`, closed stdin, an empty temporary directory, a one-line synthetic instruction to return `OK`, one or two output tokens, and a 120 to 180 second timeout. HTTP probes use the same fixed synthetic content. Probes may run in parallel only within learned provider limits. No repository content, household terms, personal data, screenshots, or user task text is used. The 15 minute text-probe cadence applies to the cheap text tier; the tool-call tier runs on discovery, after a text probe recovers a route, and after a tool-call failure, not on every text-probe cycle.

Probing has three tiers, and each tier admits the route to a different use:

1. **Text probe.** A one-line completion proves only that the route answers a tiny request. It is enough to show a route in health views, not enough to schedule agent work.
2. **Tool-call probe.** A fixed synthetic instruction to run `echo tooltest` through the harness shell tool and report the output. Agent jobs require this tier. A Cloudflare Workers AI `gpt-oss-120b` route answered chat normally but failed the OpenCode tool-call payload with a content-type error, so text-only success would have scheduled jobs that could never use tools. The probe records the exact sanitized failure and marks the route `tool_incompatible` for agent jobs while leaving per-call chat eligibility separate.
3. **Long-job evidence.** Only real, sanitized job outcomes can establish that a route survives a large prompt, a long context, and repeated tool calls. A probe never confers long-job capability, and the schema keeps probe state and job outcome state as separate fields.

The complete sanitized provider error and `Retry-After` headers are retained for these synthetic probes, with credentials removed. Probe traffic always sends a descriptive User-Agent. A 403 with Cloudflare error code 1010 from Groq or an OpenCode endpoint indicates a blocked default Python User-Agent, not a bad key; only after the User-Agent is fixed does a 401 identify a real key problem such as `api_key_expired`.

### 3.3 Health and error taxonomy

| State | Meaning and routing action |
|---|---|
| `ok` | Tiny probe succeeded; admit only if all other constraints pass. |
| `rate_limited` | Temporary limit. Honor `Retry-After`, lower concurrency when appropriate, and use another free route. |
| `quota_exhausted` | Quota is unavailable until `reset_at`; skip until then. |
| `capacity_limited` | Provider capacity is full. Back off and fall through to another free route. |
| `paid_only` | Current account or plan cannot use the route for free. Never count it as a free success. |
| `too_large` | The measured request class exceeds a route limit. Record the size class and try a larger eligible route. |
| `tool_incompatible` | The route answers text but rejects the harness tool-call payload. Keep it for chat only; never schedule agent work on it. |
| `safety_blocked` | This provider rejected the synthetic or development input class. Do not retry identical content there. |
| `transport_error` | Connection dropped, timed out, refused, reset, or failed before a response. Retry the same route first. |
| `unavailable` | Missing, deprecated, unconfigured, or provider-side unavailable. Fall through with evidence. |
| `unknown` | No current evidence. It is not treated as healthy or exhausted without a probe. |

Transport examples include `ECONNRESET`, `ETIMEDOUT`, `ECONNREFUSED`, a closed socket, and `fetch failed`. Caller validation errors, authentication configuration errors, and policy denials are not model capability failures and do not trigger blind retries.

Quota and concurrency are tracked by account group, not just model ID. Initial learned policies encode these observed 2026-12-02 behaviors as dated, replaceable evidence:

- OpenCode free models share a rolling allowance that lasts roughly 15 to 35 minutes of agent work and returns on a rolling basis after roughly 30 minutes. Separately observed allowances for Flint, Iceman, and Nemotron Lightning use separate groups only while confirmed. The allowance is per credential and organization, so the same model can have quota for one login and none for another.
- OpenRouter `:free` routes share a daily group, including `free-models-per-day-high-balance`. With a paid balance the measured allowance is 1000 free requests per day; a few agent jobs can consume all of it. Reset defaults to 00:00 UTC when the provider gives no better timestamp.
- OrcaRouter `capacity limited, retry shortly` is capacity, not model incompetence, and is the usual free state. Its current wording is `Free model capacity is limited right now. Retry shortly`; a model outside the key's scope answers `This API key does not have access to model ...`, which is `unavailable`, not a throttle.
- An OpenCode Zen `Free usage limit reached` is spent for every `opencode/*-free` route at once, so after it the job skips the other OpenCode free routes and rotates to another provider.
- NVIDIA NIM models share one account group. Start at two concurrent jobs, lower immediately on HTTP 429, and increase only after sustained successful lower-concurrency observations. Slow four to five minute steps are a health signal, not a success score. A content-safety filter rejects some inputs, including benign research subjects.
- Graphics and image attachments are unreliable on the hosted NVIDIA NIM and OrcaRouter providers: an attachment can be dropped or rejected by the provider. This is a provider-level caveat, so it is recorded once per provider and never as a model strength. The curator still offers those vision routes, but ranks them behind clean vision routes of the same tier, so they are the fallback rather than the first choice. This is about the hosted cloud providers only; a local GPU vision model is never penalized, and a local vision route stays first when it is the clean route.
- Google quota is per model per day unless the response identifies an account-wide scope; some tiers allow 20 requests per day, and a relative message such as `retry in 9h51m` or `retry in 13h` becomes an exact UTC reset timestamp.
- A Cohere trial key allows 1000 calls per month in total, not per day.
- Cloudflare plan restrictions, Hugging Face or Mistral credit requirements, and Groq large-request rejection are distinct states. None may silently become paid spend.

### 3.4 Provider registry and quota visibility

The provider registry is built around what each provider actually exposes. It never invents a remaining-quota number for a provider that has no quota API.

| Provider | Exposed signal | How the curator learns it | Reset handling |
|---|---|---|---|
| OpenRouter | Paid credit at `GET /api/v1/credits`; free-request `X-RateLimit-Limit`, `X-RateLimit-Remaining`, `X-RateLimit-Reset` headers, repeated inside 429 error metadata. | Poll credits on the discovery cycle and after any 429; read headers from every response. | Exact header timestamp wins; otherwise 00:00 UTC for the free daily group. |
| OrcaRouter | Key limits at `GET https://orcarouter.ai/api/v1/key` (`limit`, `limit_remaining`). Free capacity is not exposed. | Poll key limits; probe free capacity and parse `capacity limited, retry shortly`. | Short recheck, no invented reset time. |
| Google | No balance API. 429 text states a relative delay. | Parse `retry in 9h51m` or `retry in 13h` into an exact UTC timestamp; scope is per model unless stated otherwise. | Parsed timestamp; never a rounded guess. |
| OpenCode Zen and OpenCode free | No quota API. | One-line probe, then a tool-call probe; parse the exact error text. | Observed rolling return, learned from successful probes; no fixed promise. |
| NVIDIA NIM | No quota API. 429 and slow steps are the only signals. | Probe and job 429s; learned concurrency per account. | Conservative recheck after the 429; increase only after sustained success. |
| Cohere | No quota API. | Probe; classify trial exhaustion separately from capacity. | Monthly trial exhaustion is a long sleep, not a retry. |
| Hugging Face, Mistral | No quota API. | Probe; classify missing prepaid credits as `paid_only`. | None; requires owner action. |
| Cloudflare Workers AI | Plan gating reported at call time. | Probe, then tool-call probe. | None; requires plan or owner decision. |
| Groq | Request-size rejection at call time. | Probe with the measured request size class, not only a one-line prompt. | Retry with a larger route, not with the same content. |
| Local llama.cpp | `/props`, `/slots`, telemetry, GPU lease state. | Existing proxy and telemetry polling. | Not applicable; local capacity is a lease. |

Registry rules:

- The stored record is `(provider, adapter, credential reference, account group, organization)`. The credential reference is an opaque ID and a hash, never a key value. The registry also records the reviewed base URL, User-Agent, privacy class, enabled flag, and configuration version.
- A status snapshot records the source (`api`, `header`, `probe`, or `job_error`), the observation time, the sanitized remaining counts, the reset time, and the exact sanitized error or header set. API and header evidence outranks a probe; a probe outranks a stale snapshot. Every status display names its source and age.
- Quota is per credential and organization. When two credentials exist for one integration, the active credential is used, and the curator records which credential and organization every probe and job used. A route with quota on one login and none on another must not be reported as globally exhausted.
- Comparing or importing a credential from another system is hash-only. Test the key against that provider's own auth check with the correct User-Agent, update only where the new key works, keep a working old key when the new one is not better, back up the environment file first, and restart the depending service only when idle. This is how an expired Alpaca OpenCode Zen key (401 `api_key_expired`) was diagnosed after a misleading Cloudflare 403 was cleared by sending a descriptive User-Agent.
- A key is only ever sent to its own provider. The registry never joins a credential to another adapter's base URL.
- Before a route is marked usable for agent work, the registry requires a successful tool-call probe. Text-only success is recorded as chat eligibility, not job eligibility.
- A provider-level caveat is recorded once per provider, not per route and not per model. It describes how a hosted provider handles a request class, such as graphics and image attachments, never how strong a model is, so it never changes a capability score. The routing policy applies the caveat; the registry only records it. A local provider has no such caveat.

### 3.5 Provider leases

The router acquires a persistent lease before dispatch. Leases exist for a provider account, a quota group, a worktree, and the single local GPU. NVIDIA's initial account lease count is two. A 429 can reduce the limit immediately; recovery uses conservative additive increases. A queued job has an explicit deadline and priority. Low-priority work pauses at a safe checkpoint when free capacity is scarce rather than exhausting every free tier or buying capacity.

Initial per-provider caps are provisional and measured, not aspirational: NVIDIA NIM 2, the OpenCode shared allowance 2, OpenRouter 1, OrcaRouter 1, Google 1, and every other provider 1 until evidence supports more. That is about four strong concurrent jobs, which matches what the free tiers actually sustained. The first controlled comparison started at 2 concurrent jobs (one NVIDIA, one other provider) with everything else queued one at a time, after a baseline of 5 to 9 concurrent jobs on about 3 strong slots produced frequent 429s, constant model churn, and 1 to 2 hours to first commit. The scheduler records time to commit and model switches per concurrency setting and updates the default cap per provider and account group from that evidence.

#### Priority and urgency

Jobs are ordered by lane (lower lane number = higher priority) and within a lane by effective priority, which incorporates an age-based boost:

- ``AGE_BOOST_S = 300`` (5 minutes per priority level). After a job has been waiting, its effective priority decreases by 1 for every 300 seconds of age. This means older jobs gradually rise in priority, preventing starvation.
- The dispatcher sorts queued entries as: ``(1, lane, effective_priority, queued_at)``, so lower lane, then lower effective priority (better), then older submission time wins.
- When a lease is released (via heartbeat expiry, job completion, or cancellation), the dispatcher immediately re-evaluates waiting jobs. A more urgent job will leapfrog less urgent ones. More urgent means a lower lane number and, within a lane, a lower effective priority: the dispatcher and the slot allocator both use that order, so older jobs that aged above a fresh arrival take the slot first.

A job that waits for a slot of a provider group is noted in the database with its lane, priority, and the time it first waited (`waited_at`). The `acquire` method in ``curator/scheduler.py`` gives a fresh slot to a less urgent job only when no more urgent job that can use this group is waiting: inside the same transaction (``BEGIN IMMEDIATE``), ``acquire`` reads the unexpired `waiting_notes` rows for the group, and refuses the less urgent requester (returning nothing) whenever a strictly more urgent waiter is waiting. The requester's own note is also honored, so a waiting job is never refused by its own note and is promoted (its note is expired) when granted. Check and write happen in the same transaction; a slot a job already holds is never taken away, and no attempt is interrupted.

Wait notes expire when the job ends, is cancelled, or has not been renewed for ``WAIT_NOTE_STALE_S`` (120 seconds). The wait survives a requeue, so the job does not start at the back again. A less urgent job that is refused tries its other eligible provider groups as today. No global job cap exists by default, and one job reserves at most one group.

#### Slotted acquisition and priority

The ``LeaseManager.acquire`` method in ``curator/scheduler.py`` acquires one slot of a group within a single durable transaction. It reads existing live leases, verifies the requesting owner does not already hold a slot of the same group, checks the waiting-note table for a strictly more urgent waiter (see above), and if capacity is available, creates a new lease with a fencing token and TTL. The method records a success event for capacity recovery tracking when the acquisition fills the last free slot. Because the read and write are atomic (``BEGIN IMMEDIATE``), two concurrent processes must not both take the last free slot.

The dispatcher's ``_rescan_pass_locked`` iterates queued entries in priority order and attempts to start each one whose gates pass. If all of a job's eligible groups are at capacity, the job stays queued and later entries may still start (work-conserving scan), so one capacity-starved job cannot freeze the whole queue.

### 3.6 Free-tier accounts and the live availability loop

`CURATOR_FREE_TIER_ACCOUNTS` is a comma-separated list of provider IDs (default
empty) whose accounts have no billing, so their catalog-listed routes are
eligible as free. They surface as `free_tier` (never `free`) in the API and
survive catalog refreshes. All other paid routes stay refused. If such a route
answers that billing is required, the model is marked `paid_only` and is not
retried more than once a day. Setting it to
`CURATOR_FREE_TIER_ACCOUNTS=google,groq,cloudflare,huggingface` matches the
confirmed no-billing accounts.

The service runs a daemon thread named `curator-availability`. Once a minute (`CURATOR_AVAILABILITY_S`,
0 is off) it asks the free models that are cooling down one short question, after 1, 2, 4 and 8 minutes:
most cooldowns are guesses, and even a stated one can end early. No refusal keeps a model out for more than
15 minutes. An answer ends the cooldown at once and wakes the queued jobs that can use the model. Open models
are not asked, that would only spend what jobs need. Models never asked before are asked once, and the model
lists are read again every 6 hours.
`GET /api/provider-overview` returns one line per configured provider: status
(`open_now`, `closed_until`, `slow`, `paid_only`, `unknown`), last direct
check, answer, next check time (all timestamps are Unix seconds), and route
counts; `python -m curator probe --all` prints one line per model instead.

A person's decision always wins: a review that is still running when a job is sent back is dropped, whatever it
finds.

When a review leaves only small remarks (low), its author gets one more turn at them. After that the work is
approved with the remarks on record; small remarks never hand a job to a person.

A model that says nothing is not waited for either. When an online model has been asked and no first word has
come within three minutes (`FIRST_WORD_S`), the run ends as `capacity_limited` and the next model starts, for
workers and reviewers alike. Thinking, a running command and a compaction are not silence, and a local model is
left alone because it may be waiting for a card. In 80,000 answers 99.5 % began within two minutes, while runs
without a first word used to sit there until their time was over. The same goes for a model that is slow at every step: when it usually needs more than 30 seconds for its first word (the median of its last six steps, `CURATOR_STEADY_FIRST_WORD_S`) and another free model is ready, the job goes there with its session and leaves the slow one alone for 15 minutes. A model that made a job wait like that twice within a day, or once within the last hour, is tried after the quick ones by every job (it is never shut out). A history over 150,000 tokens is handed to the next model as a compacted copy; the full session stays and can be read. Otherwise only the few models with the largest memory were left, and those were the slow ones.

## 4. Storage and schemas

### 4.1 Keeping the curator's database small

The curator's database (`data/curator/curator.db`) can grow large because old choices repeat every route in full at every selection (about 500 KB per row), and the `SELECTION` and `CAPABLE_MODEL_RECHECK` events hold the same lists again.

**Compact choice shape** (brief, points 1–2): A choice now stores only what is needed to explain it: the chosen route and the plan's order (route id, native id, score, main reasons), and for excluded routes the count per reason with up to 5 examples each. This reduces each row from ~500 KB to under 10 KB. The shape uses a version marker ``"v": 2``: a full-shape `ranked_json` is a JSON list, a compact one is an object with ``"v": 2``. The plan stores the first 40 routes (configurable via `PLAN_CAP`) plus the total count; when the budget must shrink, the prefix is truncated but the total count and exclusion summary are never cut.

**Background shrink pass** (brief, points 2–3): Rewrites old full-shape rows into the compact shape in small batches (10 choices or 40 events each), for at most a minute in every sweep. Safety properties:
- **Beside running jobs**: a batch holds the write lock for a fraction of a second, with a pause after it. Each batch is one transaction, so a crash loses at most that batch.
- **Rebuild when quiet**: only the `VACUUM` that gives the space back waits until no job is running.
- **Safe to stop and start again**: every rewritten row is marked `shrunk_at` (migration 019) and pending queries skip marked rows, so a restart simply continues. Rows of open jobs sort last.
- **Free space first**: the pass checks free disk space before rewriting and refuses with a clear message when a rewrite would not fit. Override the minimum free MB with `CURATOR_SHRINK_MIN_FREE_MB`.
- **Retention**: full detail of heartbeats and capacity skips is kept for 14 days (`DETAIL_RETENTION_DAYS = 14`), then collapsed to one summary event per finished job. Costs, attempts, reviews, sessions and results are never deleted.

**Health check** (brief, point 3): `/health` reports the file's `size_bytes` and `reclaimable_bytes`; `GET /api/database` adds the largest tables from `dbstat`, which reads every page. The shrink pass gives back space with `VACUUM` whose working set is the now-small live content, not a second copy of the old file.

### 4.2 Storage and schemas

Use standard-library SQLite at `data/curator/curator.db`, in WAL mode with foreign keys and a schema version. The curator service is the only writer; CLI commands call its API. Every state transition and route attempt is transactional. JSON import files carry `schema_version`, `source`, `source_date`, and `retrieved_at`. Secrets remain in existing credential stores and environment variables and are never database fields.

| Table | Important fields |
|---|---|
| `providers` | `id`, `adapter`, `account_group`, `enabled`, `privacy_class`, `config_version`. |
| `provider_accounts` | `id`, `provider_id`, `credential_ref`, `credential_hash`, `label`, `org`, `active`, `auth_source`, `config_version`; never a secret value. |
| `provider_status` | `id`, `account_id`, `observed_at`, `source`, `remaining_json`, `reset_at`, `raw_sanitized_json`. |
| `models` | `id`, `family`, `snapshot`, `modalities_json`, `context_tokens`, `output_tokens`, `provenance_json`. |
| `routes` | `id`, `provider_id`, `model_id`, `native_id`, `access_type`, `free`, prices, `price_observed_at`, `quota_group`, `concurrency_group`, `enabled`, `deny_reason`. |
| `probes` | `id`, `route_id`, `started_at`, `latency_ms`, `state`, `error_code`, `sanitized_error`, `reset_at`, `request_class`, `probe_version`. |
| `provider_limits` | `group_id`, `limit_value`, `learned_at`, `evidence_probe_id`, `recovery_state`. |
| `observations` | `id`, `model_id`, `kind`, `source_type`, `source_id`, `source_date`, `raw_value`, `normalized_score`, `sample_size`, `grader_version`, `metadata_json`. |
| `scores` | `model_id`, `kind`, `score`, `confidence`, `source_count`, `scoring_version`, `computed_at`. |
| `selections` | `id`, `request_metadata_json`, `policy_version`, `scoring_version`, `ranked_json`, `excluded_json`, `free_certificate_id`, `created_at`. |
| `jobs` | `id`, `repo_id`, `worktree`, `branch`, `base_sha`, `privacy`, `kind`, `priority`, `lane`, `focus_rank`, `state`, `brief_path`, `brief_sha`, `requested_by`, timestamps. |
| `attempts` | `id`, `job_id`, `selection_id`, `route_id`, `account_id`, `org`, `attempt_number`, `transport_retry`, `stall_restart`, `session_id`, `process_group`, `started_at`, `ended_at`, `exit_code`, `error_class`, `result_class`, `cost_microusd`. |
| `sessions` | `id`, `attempt_id`, `harness`, `harness_session_id`, `directory`, `last_progress_at`, `progress_fingerprint`, `state`, `deleted_at`. |
| `job_events` | `job_id`, `sequence`, `type`, `payload_json`, `created_at`; unique deduplication key. |
| `reviews` | `job_id`, `round`, `diff_sha`, `reviewer_route_id`, `findings_path`, `ci_evidence_json`, `decision`, `created_at`. |
| `approvals` | `id`, `job_id`, `kind`, `bound_sha`, `route_id`, `max_cost_microusd`, `expires_at`, `used_at`. |
| `leases` | `resource_id`, `owner_id`, `fencing_token`, `expires_at`, `heartbeat_at`. |
| `waiting_notes` | `id`, `job_id`, `group_id`, `lane`, `priority`, `waited_at`, `expired`, `created_at`, `updated_at`. |

Monetary values use integer micro-USD. Times are UTC ISO 8601. A selection stores task metadata and model reasons, not task text. Every automatic supervisor action (stall check, stall interrupt, fresh restart, fallback, pause, commit-a-correct-edit) is a `job_events` row with a `supervisor_action` type and an evidence payload: session ID, newest message ID, part types and sizes, ages, last sanitized error, and the rule that fired. A wrong decision must be reviewable after the fact without reconstructing it from logs. Briefs and findings are local mode-0600 files referenced by hash. Default retention is 90 days for probes, 30 days for verbose events, and 180 days for sanitized job metadata. Capability observations and aggregate scores persist longer. Deleting a job deletes its brief and findings without deleting unrelated benchmark history.

## 5. Capability scores

### 5.1 Kinds and evidence

The seven public kinds are `frontend_ui`, `backend_agentic`, `tests_ci`, `reasoning_planning`, `vision_research`, `long_context`, and `writing`. `small_fix` is a routing feature that favors a fast adequate model, not an eighth leaderboard.

| Source | Use and safeguards |
|---|---|
| Public leaderboards | Import dated snapshots. WebDev Arena informs UI, CursorBench informs agentic coding, SWE-bench Pro informs backend and CI fixing, and Terminal-Bench informs terminal and agentic work. A raw Elo is never compared directly with a pass rate or another site's Elo. |
| Alpaca benchmarks | Read authoritative per-model general, SharedLLM, and multistep files and their backing snapshots. Map test categories to kinds, keep suite and grader versions separate, and never let What's New rounding become the score input. |
| Verified job outcomes | Use accepted review, passed real CI, send-back, and abandoned outcomes. Transport, quota, privacy denial, and capacity failures contribute no capability observation. Repeated attempts on one job are correlated and count once per difficulty bucket. |

The initial manually seeded observations are dated 2026-12-02 and marked provisional until an importer verifies the source snapshot: WebDev Arena approximately 1664 for DeepSeek V4.1 Flash, 1656 for Kimi K3, 1622 for GLM 5.3, and 1769 for Gemini 4 Carbon; CursorBench identifies Gemini 4 Neon as the leader; SWE-bench Pro and Terminal-Bench supply additional evidence without invented seed values. UI routing starts with DeepSeek V4.1 Flash, Kimi K3.x, then GLM 5.3 among eligible free routes. Backend and test routing starts with Flint, DeepSeek, then GLM. These are priors, not permanent hard-coded ranks.

### 5.2 Normalization, combination, and decay

For each source, kind, and dated snapshot, normalize a model to a percentile from 0 to 100 against models in that same snapshot. Alpaca pass rates are normalized within the same suite, test category, and grader version. Missing evidence remains unknown, never zero.

Each observation has effective weight:

```text
w = source_reliability * recency * sample_confidence
recency = 0.5 ** (age_days / source_half_life_days)
sample_confidence = min(1, sample_size / required_samples)
```

Initial configurable half-lives are 120 days for public snapshots, 90 days for Alpaca benchmarks, and 45 days for verified job outcomes. Raw observations are retained; decay is recomputed. Source reliability and required sample sizes are versioned configuration, not model output.

Combine with a neutral prior of 50:

```text
score = (prior_weight * 50 + sum(w_i * score_i)) / (prior_weight + sum(w_i))
confidence = sum(w_i) / (prior_weight + sum(w_i))
```

Before combination, winsorize an individual job-outcome observation and cap each independent source family at 50 percent of total weight. A single source produces only a `provisional` score. `established` requires two independent source families and a configured confidence floor. Provider health, probe latency, price, and quota do not change capability scores.

The ranker filters hard constraints first, then calculates a versioned utility from capability, confidence, recent verified success, and expected latency. Cost is a hard ceiling and paid routes are a separate lower-priority tier, not a small penalty that a strong model can overcome. Ties prefer the lower expected latency, then the newest snapshot at the same price, then stable route ID. The DeepSeek V4.1 Flash 1017 snapshot is preferred over V4 Pro under that rule while their observed prices remain equal.

Every returned reason includes score, confidence, contributing source dates, expected cost, probe age, and policy filters. A score cannot explain away an exclusion.

## 5.3 Model Roster

The curator maintains a **Model Roster** so the orchestrator (the model that decides what runs next) knows its own capabilities and the models it can use. The roster is exposed at `GET /api/roster` and provides:

### 5.3.1 Model Cards

One card per **route** (not per model), built from real database columns (`routes` and `models` tables) and measured outcomes:

| Field | Source |
|---|---|
| `model_id`, `route_id`, `provider_id`, `native_id`, `family` | `routes` table |
| `context_tokens`, `context_provenance`, `output_tokens` | `routes` table |
| `tool_support`, `vision`, `free`, `privacy_class`, `enabled` | `routes` table |
| `price_in_microusd`, `price_out_microusd`, `price_observed_at` | `routes` table |
| `modalities`, `structured_output`, `speed_tier`, `quota_info` | `routes.card_json` |
| Measured results per kind | `scores`, `observations`, `attempts`, `reviews` tables |

Each measured value includes its **source** (`scoring`, `observation`, `measured`, `track_record`) and **sample count**. Unknown values stay unknown—never invented. A model with multiple routes gets a separate card per route.

### 5.3.2 Skill Ratings

Five skills are rated 0–100: `coding`, `review`, `planning`, `long_context`, `vision`.

Ratings use **Bayesian shrinkage** toward the model's family strength:
- Family priors derive from `STRENGTH_ORDER` in `scoring.py` via `strength_rank(kind, route)` (rank in the ordered family list), not from public leaderboards
- Measured scores (from `scores` table, normalized observations, job success rates, track record) pull the rating toward evidence
- Formula: `(mean * samples + prior * 5) / (samples + 5)` where `mean` is the sample-weighted mean of all evidence
- Few samples → rating stays near family prior; many samples → rating reflects measurements
- Each rating includes a one-sentence explanation: source, sample count, and how much it was pulled toward the prior

### 5.3.3 Orchestrator Self-Knowledge

The orchestrator's own card includes:
- Its `model_id`, `route_id`, context size (from `CURATOR_ORCHESTRATOR_ROUTE`; "not set" if absent—no fallback to first local model)
- Its own skill ratings and weak points (from calibration)
- A **text form** (≤ 6,000 chars) the orchestrator model can read in-context:
  ```
  ORCHESTRATOR: qwen3-30b--q4_k_m
    Context: 131072 tokens
    Ratings: coding=72, review=68, planning=70, long_context=75, vision=55

  CODING:
    model_opencode_flint-40b-free (opencode) [80] OPEN
    model_opencode_kimi-k3-free (opencode) [75] OPEN
    model_local_qwen3-30b--q4_k_m (local_proxy) [70] COOLING until 2026-12-23T10:00:00Z
  ...
  ```
  Format: who am I, then per skill the best 5 open now, then best 5 cooling with time.

### 5.3.4 Reviewer Selection

`rank_reviewer_routes` (in `curator/reviewer.py`) sorts candidates by the roster's **review rating** (continuous 0–100), keeping all existing rules:
- Never the author model (from HEARTBEAT/DONE events)
- Privacy respected (private jobs → local routes only)
- Free routes only
- Healthy probe state
- Models rated at least like the author first
- If none of them can be asked now: at once the household's own model, then the best of the rest. A review never waits for a better model

The old boolean `is_strong_reviewer` (family in `STRONG_REVIEW_FAMILIES`) is no longer used for ranking; `approval_counts` retains its meaning for when a reviewer's approval may finish a job.

The same rule holds for a complaint: when a reviewer whose approval would not count finds faults, the next reviewer reads the work for itself (`AI_REVIEW_WEAK`), and only a second complaint, or nobody else to ask, sends the job back.

### 5.3.5 Worker Selection

Worker selection is **the router's responsibility**, not the roster's. The roster provides ratings; `curator/policy.py` and `curator/router.py` choose workers based on capability floor, free-first, privacy, and capacity.

### 5.3.6 API

```
GET /api/roster
```

Returns:
```json
{
  "orchestrator": { ... },
  "models": { "route_id": { ... ModelCard ... } },
  "text_form": "ORCHESTRATOR: ...\nCODING: ...\nREVIEW: ...\n...",
  "updated_at": "2026-12-23T06:49:49.632736+00:00"
}
```

Requires normal token auth (`Authorization: Bearer <CURATOR_TOKEN>`).

### 5.3.7 Performance

Target: roster build **under 200 ms** with 1,200 routes and 50,000 attempts; text form **under 50 ms** within 6,000 chars. Measured in `test_performance_under_load` (currently 300 ms with 1,200 routes, no attempts inserted — target not yet met).

### 5.4 Model ratings from live jobs

`curator/model_stats.py` rates each model over a period (7 days, 30 days, all) from finished live jobs:

- output tokens per second (output tokens divided by seconds spent on finished attempts)
- median time to finish a job
- finished jobs
- accuracy: share of finished work accepted without fixes (latest review committed and no issue-finding review on the job)
- completeness: share of finished work where all checks passed (latest review committed)
- for reviewers, the findings that were confirmed (an issue-finding review that is the final word on the job)

A job that several models worked on counts for each by its share of the kept work (output tokens), not in full. Interrupted attempts and provider limits never count against a model. Unknown values are reported as `unknown`, never zero. The attempt counting is reused from `curator/scoring.py` (`job_track_record`) instead of being copied.

The ratings also show "hands in no work": over the last days, how many real tries of a model ended without any change in the worktree although no provider fault, limit, person stop, maintenance, or restart ended the attempt (a `no_progress` attempt, or a `verification_failed` attempt that handed in no commit). Test runs and benchmarks do not count, and neither do attempts with an ambiguous end (`stalled`, `looping`, `timeout`). The tally lives in `curator/scoring.py` (`no_work_record`), keyed by route and kind; the ratings aggregate it per model. Fewer than `NOWORK_MIN_TRIES` (3) tries say `unknown`, never 0, and a model with no judged tries is shown as `unknown`, not as a clean record.

Winners (best writer, best reviewer, fastest, best all round), each with the number of jobs behind it (jobs worked), are served by `GET /api/models/ratings?period=...&kind=...`. A model with fewer than `MIN_JOBS_TO_WIN` finished jobs is listed but cannot win; eligibility uses the number of jobs worked, not the share-weighted `finished_jobs` value. The all-round score is `0.5 * accuracy + 0.3 * speed + 0.2 * review`, each component 0-100: accuracy is finished work accepted without fixes, speed is faster-than-or-equal to the typical finish time, and review is the share of the model's issue findings that were confirmed. A model whose any component is unknown cannot win all round.

On the dashboard's Curator tab, the ratings panel folds unrated models (those with fewer than `MIN_JOBS_TO_WIN` finished jobs) behind a single button labeled "Show N models that are not rated yet" (where N is the count of unrated models). Clicking the button opens the list and changes the label to "Show fewer"; clicking again folds the list back. The fold state is kept while the page reloads its numbers and when sorting. Sorting puts unknown values last in both directions. There is no button when all models are rated, or none is. This keeps the ratings page short on phones, where a card per model would otherwise make the page tens of thousands of pixels long.

## 6. Routing policy and fallback

### 6.1 Selection order

Selection is deterministic for a fixed catalog, policy, scoring version, and request:

1. Validate the request and derive prompt tokens, required output tokens, attachments, and API feature needs. Caller-supplied privacy, free-only, cost, context, and vision constraints are authoritative.
2. If `kind` is `auto`, use deterministic metadata rules or the enabled local classifier. The classifier returns only a strict kind and task-feature JSON object. It cannot emit a model ID or alter constraints.
3. Exclude denied, tombstoned, incompatible, insufficient-context, non-vision, over-budget, unapproved-account, and privacy-ineligible routes. Private means local adapter only.
4. Partition remaining routes into free and paid. Rank free routes by kind-specific utility and adequate small-fix latency.
5. Probe every eligible free route whose health is missing or stale, subject to account limits. Use all eligible free routes in rank order until one completes verified work or each has a recorded terminal outcome for this request. A route that is currently rate limited or quota-blocked is skipped for now, not waited on: the scheduler moves to the next strength-ordered candidate and rechecks the whole list every three minutes. Throttle rotation applies inside a job: when a running attempt ends `rate_limited`, `capacity_limited` or `quota_exhausted`, the job moves to the next candidate in a different account group, and the routes that share the throttled group move behind every other group (a spent quota drops them for this request with `quota_exhausted` evidence, because they share the limit). Before a deferred route in a throttled group is tried, the job waits a 60 second cooldown. The harness session the throttled route left behind is continued on the next model (`opencode run -s <session> -m <next>`), so a provider throttle never throws away the work done so far. The job records `THROTTLE_ROTATE` and `THROTTLE_COOLDOWN` events. When strong free capacity is short, focus mode gives the strongest available routes to the highest-priority lane and queues the rest at a safe checkpoint.
6. Only after all free routes are exhausted or demonstrably lack the required capability may the policy request paid approval. If approval and cost headroom already exist, try the approved paid routes in the fixed order below. A queue never escalates to paid by itself, and a cascade is bounded: one strong model per job (its free tier first, its paid tier only when approved), because a fallthrough for a capability failure restarts the job from zero (a provider throttle instead continues the session, see step 5).
7. Return a ranked selection and reasons. If no route is allowed, return `no_eligible_model`, `waiting_for_free_capacity`, or `paid_approval_required`; never silently relax a rule.

A route that keeps taking real jobs of one kind and handing in no change goes to the end of the line for that kind. `curator/scoring.py` tallies, per route and kind over the last `NOWORK_WINDOW_DAYS` (7) days, the tries that can be judged either way and how many handed in nothing (see "Model ratings from live jobs" above for what counts). When at least `NOWORK_MIN_TRIES` (3) tries are known, the most recent determinate try was not a success, and at least half the tries handed in no work, `curator/policy.py` puts the route behind every other free capable route for that kind of work, with the reason ("hands in no work: 7 of 9 tries in the last 7 days") recorded in the job's `SELECTION` event. The route is never shut out: when it is the only free route left, the same placement leaves it first and it gets the job at once, because a job never waits. A success as its newest try moves it back up immediately, since the tally is recomputed at every selection; an older success followed by empty tries does not.

Besides the per-kind tally, the policy also judges a model on its whole record over the last `HOPELESS_WINDOW_DAYS` (7) days: a model that worked on at least `HOPELESS_MIN_JOBS` (4) jobs and finished none, or had at least `HOPELESS_MIN_REVIEWS` (8) reviewed results and none passed, gets the same end-of-the-line treatment (reason like "finished none of its jobs in the last 7 days"). A model the request explicitly asked for is judged by its own work, never by this record.

A free exhaustion certificate lists every eligible free route across every discovered provider, its probe or attempt ID, terminal classification, evidence time, and reset time. `model not found`, plan restrictions, quota, capacity after its retry budget, safety rejection, and measured request-size rejection are evidence for that route and request class. A stale log message or a successful process is not evidence. Paid selection requires this certificate to be current and complete.

### 6.2 Paid guard

The default is `free_only=true` and `max_cost=0`. Environment variables such as the legacy `ALLOW_PAID` cannot by themselves authorize spend. Paid dispatch requires:

- A complete free exhaustion certificate, or a documented small subtask whose required capability is absent from every remaining free route.
- At least one failed free job attempt, so a paid model is never the job's first model. This intentionally tightens the legacy explicit-paid-first exception.
- A human approval scoped to this job, subtask, route, current free certificate, maximum cost, and expiration.
- Fresh known prices and a worst-case estimate using actual input tokens plus the bounded maximum output tokens. Unknown price or insufficient balance information blocks rather than guesses.

The only initially allowed paid last resorts, in order, are:

1. OpenRouter `deepseek/deepseek-v4.1-flash-1017`, observed at $0.02 input and $0.20 output per million tokens.
2. Cline Pass `deepseek-v4.1-flash-1017`, observed at $0.15 input and $0.60 output per million tokens.

Prices are re-read before dispatch and the dated values above are not assumed to remain current. Kimi on Cline is denied unconditionally. Specifically banned expensive Gemini tiers require new owner policy, not a model's recommendation. An agy job can never use a Google One credential or quota group. A requested paid model cannot jump ahead of a healthy free model.

### 6.3 Attempt state machine

Each attempt has one structured terminal result. The runner examines that result and its own exit code; it never greps a successful log for words such as `quota`.

- On transport failure before verified completion, interrupt and quiesce the old session, then retry the same route up to three times with a 20 second initial backoff plus bounded jitter. A dropped connection does not lower capability or consume a fallback slot.
- On quota, capacity, safety, unavailable, paid-only, or request-too-large failure with a nonzero or otherwise failed terminal result, record evidence and fall through to the next eligible free route.
- On caller error or invalid brief, stop for correction rather than churning providers.
- On process exit zero, run completion verification. Exit zero with no new commit, a dirty tree, exhausted context, unfinished tests, or a live session is not done.
- On a stall, diagnose before acting. Five minutes without streamed content growth while no shell command is running is the trigger to investigate, not to kill. The supervisor reads the newest session messages through the harness API (part types, sizes, ages, last error), records what it saw, and interrupts only a pending generation or tool call with no progress. A long reasoning stream and a long shell tool are both healthy; the reasoning stream must be measured by content growth, because the session's `time.updated` field does not advance while reasoning streams. A subagent stuck on 429s is not a long shell tool and is a stall.
- After a confirmed stall, interrupt the harness session by ID and restart the same model in a fresh session whose prompt resumes from `git status`, `git log --oneline -5`, and `git diff --stat` in the worktree. Allow two fresh restarts on the same model before falling through to another route. Never force an in-context compression summary. A stall restart is not a capability observation.
- When a tiny job keeps bouncing between models but a correct edit already exists in the worktree, the supervisor reviews that edit, commits it with the prescribed message, and continues the review gate. It does not keep spending free capacity on a job that is already correct.
- Once a response has started streaming to a per-call client, do not switch models behind the client's back. Return a retryable error with the attempt ID. Before the first token, the normal same-route retry and fallback rules apply.
- Never repeat a side-effecting tool call. The curator routes model generation; the calling harness owns tools. The supervisor serializes whole agent attempts so two models cannot act in one worktree.

Every routing change is tested with a fake harness before use with real providers. Fixtures cover exit codes, stdout and stderr interleaving, successful text containing quota words, transport errors, partial streams, 429 responses, and stale sessions.

### 6.4 Capacity fallback and capable-model recheck

A job is never left queued behind one provider group while any other eligible free route, hosted or local, has capacity. The requested model is the first preference, never a hard pin:

- Every submission records the ordered list of capacity groups the job is eligible for, derived from the same policy selection the run applies (privacy, free-only, route health, probe states, capability floor). The requested model's group leads; every other eligible group follows.
- A local model comes after the online ones, unless it is faster: when it has finished at least three jobs and our own records give it fewer minutes to an **approved** result than an online model, it goes before that model (`local_is_faster` in `curator/scoring.py`). The records follow every job, so the order corrects itself. The household's voice assistant still comes first on the graphics cards, and one local job runs at a time.
- The dispatcher starts the job as soon as ANY eligible group has a free lease slot. A periodic rescan (`CURATOR_DISPATCH_RESCAN_S`, default 5 seconds) re-evaluates waiting entries when a lease releases, a capacity is raised, or a lease expires. The rescan is a cheap local pass over the waiting entries: no provider calls.
- A global active-job cap (`CURATOR_MAX_ACTIVE_JOBS`, default 0 in compose, meaning no global job cap) is optional. Provider-account lease caps and the local GPU cap bound concurrency; a queued job starts whenever any eligible provider group has a free slot, and the dispatcher reserves only an active job's preferred group until the router acquires a real provider lease (a job already holding a provider lease counts only against that leased group). Local (GPU) jobs also respect the local group's lease holders, including an online job using a local fallback, so a local job never tight-loops on capacity requeue.
- A run whose every eligible route was skipped for capacity returns to `queued` with a `CAPACITY_REQUEUE` event instead of a terminal failure. No lease and no attempt row leaks across the requeue.
- Before queueing or failing a job that found no model, the curator runs one bounded capable-model recheck: a single catalog refresh pass, throttled by a 30 second cooldown so a burst of jobs cannot storm the providers with discovery passes, plus a full re-selection across every provider and the local models under the job's constraints. The outcome is observable as a `CAPABLE_MODEL_RECHECK` event carrying the capable routes, the exclusions, and whether any group has capacity.
- The recheck never loosens a guard. Privacy (private means local only), free-only, the paid guard, and the capability floor apply to the recheck selection exactly as they apply to the first one.

## A job writes only in its own folder

`curator/confine.py` is the shell of the commands an OpenCode agent runs. It finds the job's folder, asks the
Linux kernel (Landlock) to refuse every write outside a short list, and becomes the real `bash` with the arguments
unchanged. What a command starts inherits the limit. Reading and running programs stay free.

- **The job's folder**: the direct child of a folder in `CURATOR_WORKTREE_ROOTS` that contains the working folder;
  otherwise the nearest folder with a `.alpaca-router` marker; otherwise a reviewer's `/tmp/curator-review-*` folder.
  A command anywhere else is not a job's and is not limited.
- **Writable**: that folder, its git data (its own git dir, and `objects`, `refs` and `logs` of the shared one),
  `/tmp`, `/dev` and the download caches of npm, pip, Gradle, NuGet and Playwright. Hooks and settings of the shared
  repository are not, nor are other jobs' folders, Curator's own code and database, or installed packages.
- **Started by its path with `python3 -I`**: with `-m`, Python looks in the job's folder first, and an Alpaca job
  would run its own copy of the program.
- **Wiring**: `python -m curator.opencode_setup` installs the shell at `CURATOR_CONFINE_SHELL` (default
  `~/.local/bin/curator-confine`) and `curator serve` points `SHELL` at it. The agent program itself is not limited,
  because it saves its session in the home folder.
- **OpenCode's own file tools** do not use the shell. They are refused outside the project by
  `permission.external_directory` in Curator's copy of the OpenCode settings; `/tmp`, the job briefs and OpenCode's
  saved tool output stay open. The last rule that fits wins, so `"*": "deny"` has to come first.
- **PI** starts `/bin/bash` unless its settings name a shell. Those settings are the owner's file, which Curator does
  not change, so PI jobs are not limited.

`/health` reports `confined`. Where the kernel has no Landlock, commands run as before. To see what a folder may
write: `cd <folder> && python3 -I /app/curator/confine.py --check`.

## 7. API

### 7.1 Recommendations

`POST /v1/curate` accepts:

```json
{
  "task_text": "Optional synthetic or caller-supplied task description",
  "kind": "auto",
  "constraints": {
    "free_only": true,
    "max_cost": 0,
    "privacy": "private",
    "min_context": 32768,
    "needs_vision": false
  }
}
```

`kind` may be `auto` or one of the seven public kinds. `auto` without task text is an error. Privacy defaults to `private`, free-only to true, and maximum cost to zero. Context and vision are inferred conservatively from concrete request features when omitted. Task text, when supplied, is used only in memory by deterministic rules or a local classifier and is not written to selection logs.

A successful response contains a `selection_id`, normalized task metadata, ranked candidates, excluded candidates with reason codes, and a free-certificate summary. Each candidate includes route and canonical model IDs, provider, native model ID, capability and confidence, expected latency and cost, health and reset time, and human-readable reasons. No credentials or prompt text are returned.

Related endpoints are:

- `GET /v1/curator/catalog` and `GET /v1/curator/health` for sanitized state.
- `GET /v1/curator/providers` and `GET /v1/curator/providers/status` for the registry and current quota snapshots: credential label, organization, source (`api`, `header`, `probe`, `job_error`), remaining counts, reset time, and observation age. No key is ever returned.
- `POST /v1/curator/refresh` and `POST /v1/curator/probes` for authenticated manual scheduling. A probe request names the tier (`text` or `tool_call`) so a manual text probe cannot admit a route to agent work.
- `POST /v1/curator/feedback` for verified review and CI outcomes linked to a selection, never anonymous text feedback.
- `GET /v1/curator/jobs/<id>` and `GET /v1/curator/jobs/<id>/events` for progress. Events include the `supervisor_action` evidence rows, so a stall interrupt or fallback can be reviewed with the data that caused it.
- `POST /v1/curator/jobs`, `/pause`, `/resume`, `/cancel`, `/approve`, and `/review` for authenticated composer control.

### 7.2 OpenAI-compatible routing

The service exposes `GET /v1/models` and `POST /v1/chat/completions`. Virtual model names are:

| Virtual name | Meaning |
|---|---|
| `alpaca/auto-ui` | Frontend and UI route. |
| `alpaca/auto-backend` | Backend and agentic coding route. |
| `alpaca/auto-tests` | Test and CI repair route. |
| `alpaca/auto-research` | Reasoning, writing, and research route; attachments activate eligible vision routes. |
| `alpaca/auto-long` | Route with sufficient verified context. |
| `alpaca/local-only` | Local routes only, regardless of other headers or fallback state. |

The optional headers `X-Alpaca-Privacy`, `X-Alpaca-Free-Only`, `X-Alpaca-Max-Cost`, `X-Alpaca-Min-Context`, and `X-Alpaca-Task-Kind` add constraints; they cannot remove credential-scope restrictions. `private` always wins over an alias. Hosted auto aliases are enabled only for clients explicitly configured for development data. Clients for private work receive a local-only credential that cannot mint a hosted selection.

Responses include `X-Alpaca-Route`, `X-Alpaca-Selection`, and `X-Alpaca-Attempt-Count`. Normal responses preserve usage, finish reason, tools, and streaming semantics supported by the selected adapter. Local model resolution remains inside the existing proxy so a virtual route cannot recursively call itself.

### 7.3 Claude and MCP

Claude Code requires an Anthropic Messages adapter at `POST /v1/messages`, not an incorrect reuse of the OpenAI path. It maps messages, system prompts, tools, images, usage, and streaming events to the same internal selection and attempt pipeline.

The local MCP server exposes this initial read-only tool:

```json
{
  "name": "curate_model",
  "description": "Rank eligible models without sending task text to hosted classifiers.",
  "inputSchema": {
    "type": "object",
    "required": ["kind", "constraints"],
    "properties": {
      "task_text": {"type": "string"},
      "kind": {"type": "string"},
      "constraints": {
        "type": "object",
        "required": ["free_only", "max_cost", "privacy", "min_context", "needs_vision"],
        "properties": {
          "free_only": {"type": "boolean"},
          "max_cost": {"type": "number", "minimum": 0},
          "privacy": {"enum": ["private", "dev"]},
          "min_context": {"type": "integer", "minimum": 1},
          "needs_vision": {"type": "boolean"}
        }
      }
    }
  }
}
```

Later composer MCP tools are thin authenticated calls to job endpoints. They cannot approve their own paid spend, push, merge, or deployment.

## 8. Harness integration

All examples use loopback by default. Remote access requires TLS, authentication, an explicit client scope, and a non-loopback bind chosen by the owner. API keys are local curator credentials, not provider keys.

| Harness | Connection | Models and required adapter behavior |
|---|---|---|
| OpenCode | Preferred plugin calls `/v1/curate` and launches the exact native provider/model. Alternatively configure an OpenAI-compatible custom provider with base URL `http://127.0.0.1:11436/v1` and a curator key. | Plugin mode preserves CLI-only free providers, session IDs, interrupts, and tools. HTTP mode uses `alpaca/auto-ui`, `alpaca/auto-backend`, `alpaca/auto-tests`, and `alpaca/local-only`, restricted to adapters that support the requested API features. |
| Cline | First-class job harness: the curator ships a native Cline adapter (`curator/cline_client.py`) that drives `cline --json` in headless mode and reads Cline's local session registry/messages for the stall watchdog. A job selects it with `--harness cline` (CLI) or `{"harness": "cline"}` (`POST /api/jobs`); OpenCode stays the default. Cline 3.0.77 is pinned in `Dockerfile.curator`. | The adapter passes `--provider`/`--model` from the selected route's native model id (`provider/model` split) and passes the prompt on stdin. It never passes `--key` and never logs keys; provider keys come from Cline's own environment/config (`OPENROUTER_API_KEY`, `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `AI_GATEWAY_API_KEY`, `V0_API_KEY`, `CLINE_API_KEY`, or `cline auth ...` config). Resume uses `--id <session-id>`. No running-run message injection and no verified scriptable compaction exist, so those flags are false. |
| PI | First-class job harness: the curator ships a native PI adapter (`curator/pi_client.py`) that drives `pi --provider ... --model ... --print --mode json` and reads PI session files for the stall watchdog. A job selects it with `--harness pi` (CLI) or `{"harness": "pi"}` (`POST /api/jobs`); OpenCode stays the default. PI 0.83.0 is pinned in `Dockerfile.curator`, and the host's `~/.pi` is mounted read-write so PI's `models.json` (custom providers such as `orcarouter`), `auth.json`, and sessions persist. `curator/pi_setup.py` syncs provider keys from the OpenCode auth file and environment keys into PI's `auth.json` at start, preserving existing valid entries and printing only provider names, never values. | PI resolves models across its configured providers; catalog prefixes map to PI provider names (`opencode_zen/...` -> `opencode`, `hf/...` -> `huggingface`, `gemini/...` -> `google`, `claude/...` -> `anthropic`, unknown prefixes pass through for host-defined providers). Sessions are `.jsonl` files: the adapter synthesizes the message shapes the watchdog already reads, resumes with `--session <id>`, and treats a session with no live writer as quiesced. |
| agy | Use the wrapper or plugin that sets the OpenAI-compatible base URL and attaches repository privacy metadata. | The agy credential scope denies Google One groups and all unapproved spend. Virtual model names are the same; direct inherited Google credentials are not used. |
| Claude Code | Register the MCP server for `curate_model`. For routing, set the Anthropic-compatible base URL `http://127.0.0.1:11436` and a curator token after the Messages adapter is enabled. | Use virtual model names through `/v1/messages`. As a worker, Claude Code uses the existing native harness adapter with one session and worktree. It can recommend a model through MCP but cannot self-approve or edit the review verdict. |
| SharedLLM and Jarvis | Use only a local-only credential and `http://127.0.0.1:11436/v1`, or the compose-internal equivalent. | Only `alpaca/local-only` is exposed. The process has no hosted-provider credentials, and the policy and socket tests prove that fallback cannot leave the box. |

Configuration generated by the dashboard includes the base URL, allowed model names, privacy scope, and tool schema, but never provider secrets. A connection test verifies route policy with a synthetic prompt before the harness is enabled.

### Harness registry

`curator/harnesses.py` is the one list of harnesses; `GET /api/harnesses` adds what is installed, its version and whether it is signed in.

| Harness | Runs jobs | Past sessions readable | Price |
| --- | --- | --- | --- |
| OpenCode | yes | yes | free |
| PI | yes | yes | free |
| Cline | yes | yes | free |
| Claude Code | not yet | after an import | subscription |
| Codex | not yet | after an import | subscription |
| Antigravity | not yet | after an import | free |

A job on a harness without a job client is refused with 422. A subscription harness also needs its name in `CURATOR_SUBSCRIPTION_HARNESSES`; Curator never chooses one by itself.

### Importing sessions of Claude Code, Codex and Antigravity

Their history folders are not mounted into the container: the folder lock limits writing only, so any job could read every private conversation. A person copies the sessions of one project on the host:

```bash
python3 -m curator.history_import --folder /path/to/project
```

It takes only sessions that never worked outside that folder, replaces secrets in every value, writes to `data/curator/history/` and prints how many it took and left out. **Every job can read what was imported, also a job on an outside model.** Delete the file there to take a session back.

`GET /api/harness-sessions?harness=...` lists sessions, `GET /api/harness-sessions/{harness}/{id}/messages` reads one. Sessions of OpenCode and PI are shown only when they worked inside a worktree root or a folder in `CURATOR_HISTORY_FOLDERS`.

## 9. Job supervisor: replacing the runner and watchers

Phase 1 exposes `python -m curator run --brief <path> --worktree <path>` and `python -m curator watch <job-id>`. The run command is an API client, not a second database writer. It accepts an optional preferred free model but never a paid first model. A job also names its harness: `--harness opencode|pi|cline` (default `opencode`, also `{"harness": "..."}` on `POST /api/jobs`, validated against the same names and persisted in the `jobs.harness` column so a resumed run and its AI fixups re-run on the same harness). It emits structured JSON events and compatibility lines such as `COMMIT`, `IDLE15m`, `STALL_CHECK`, `STALLED`, `RESTARTED`, `DONE`, `FAILED`, and `HEARTBEAT` so existing monitoring habits can migrate without keeping the shell scripts. The compatibility lines are projections of persisted events, never the source of truth.

### Cline harness (verified)

Verified with the real `cline` CLI `3.0.77` (installed locally in an uncommitted worktree folder for inspection; the image pins the same version). The adapter is `curator/cline_client.py`.

**Command line (headless job run).** One-shot, non-interactive, exits when the turn finishes:

```text
cline --json [--id <session-id>] [-c <cwd>] [-t <seconds>] [-P <provider>] [-m <model-id>] "prompt"
```

The prompt may also be piped on stdin (the adapter passes the prompt on stdin so it is not exposed in argv). `--json` streams NDJSON events to stdout. `-t/--timeout` bounds the run (seconds, default 0 = no timeout in Cline; the supervisor applies its own timeout). `-c/--cwd` sets the working directory. `--auto-approve` defaults to true for headless runs; the adapter does not pass `--key` and never puts a key in argv or logs.

**Keys / provider selection.** Keys reach Cline through its own environment or config, never through the command line: `CLINE_API_KEY`, `OPENROUTER_API_KEY`, `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `AI_GATEWAY_API_KEY`, `V0_API_KEY`, or config saved by `cline auth --provider ... --apikey ... --modelid ...` in Cline's config dir. The adapter splits a Curator route native id on the first `/` into `--provider` and `--model` (for example `openrouter/<model>` -> `-P openrouter -m <model>`); the provider name must be one Cline knows. It does not guess or hardcode provider mappings.

**Event format (NDJSON, one JSON object per line).** Observed top-level shapes:

- `{"ts":..., "type":"agent_event", "event":{...}}` where `event.type` is one of `iteration_start`, `content_start`, `content_end`, `usage`, `iteration_end`, `error`, `done`. `content_start`/`content_end` carry `contentType` (`reasoning`, `text`, or `tool`) and fields such as `reasoning`, `toolName`, `toolCallId`, `input`, `output`, `durationMs`. `usage` carries token counts (`inputTokens`, `outputTokens`, `totalInputTokens`, `totalOutputTokens`, `totalCost`; reasoning/cache breakdown is not always present). `done` carries `reason`, `text`, `iterations`, `usage`.
- `{"ts":..., "type":"run_result", "finishReason":..., "iterations":..., "usage":{...}, "aggregateUsage":{...}, "durationMs":..., "text":..., "model":{...}}` (final line on a completed run).
- `{"ts":..., "type":"error", "message":...}` (provider/model/rate-limit error; run may exit non-zero).

The adapter does not depend on undocumented fields; it reads session messages from Cline's session files for watchdog/history and treats NDJSON as the live event stream.

**Session storage (verified).** Under the Cline data dir (`CLINE_DATA_DIR` or `~/.cline/data`):

- `db/sessions.db` (SQLite) table `sessions` is the session registry. Verified columns include `session_id` (primary key), `source`, `pid`, `started_at`, `ended_at`, `exit_code`, `status`, `interactive`, `provider`, `model`, `cwd`, `workspace_root`, `prompt`, `metadata_json`, `transcript_path`, `hook_path`, `messages_path`, `updated_at` (and subagent/schedule columns). Normal headless runs appear here.
- `sessions/<session_id>/<session_id>.json` stores session metadata; `sessions/<session_id>/<session_id>.messages.json` stores messages (`{version, updated_at, agent, sessionId, origin, messages:[...], system_prompt}`), where each message has `id`, `role`, `content` parts (`text`, `thinking`, `tool_use`, `tool_result`), and assistant messages may carry `modelInfo` and `metrics`.
- Other db files exist (`tasks.db`, `session-search.db`, `hub-runs-hub-production.db`, etc.); `hub_runs` is for hub/zen background runs, not the normal session registry.

**How to go on with a session (resume).** Pass `--id <session-id>` with the same Cline command; Cline resumes that session. The session id is the `session_id` value from `sessions.db` / the session folder name.

**How to stop one.** There is no verified RPC/abort control for a headless `cline --json` process. `interrupt_session` looks up the live run by exact session id in the client's run registry, signals the process group (SIGINT -> SIGTERM -> SIGKILL escalation), and returns `True` only when a signal was delivered; it returns `False` when no matching live run exists. The supervisor/RunHandle can also terminate the process group directly.

**What does not exist / not implemented.** No `--mode rpc` headless control channel was found (the CLI exposes `--json` streaming, not PI-style RPC commands). No verified scriptable "compact this session" operation; `can_compact` is false. No way to inject a message into a running one-shot process; `can_take_message_while_running` is false. Token counts come from session metadata usage when present; missing counts are reported as unknown (never 0).

### 9.1 Ownership and session hygiene

- Each job owns one branch, one canonical worktree under an allowlisted development repository, one attempt lease, and one active harness session. A fencing token rejects events from an older attempt.
- Before the first attempt, a retry, a fallback, a resume, and final verification, list all harness sessions from inside that project. Do not sort by assumed recency and never truncate with `head`.
- Resolve each session's canonical directory and updated time. Interrupt every session in the job worktree active in the last 15 minutes by session ID. Killing `opencode run` alone is not sufficient. Verify the interrupt and the absence of a writer before releasing the next attempt.
- Track child processes by process group and harness session ID. Cancellation interrupts the server session first, then terminates an orphaned client process group if needed. It never interrupts sessions in another worktree.
- Stopping the client does not stop its session: the OpenCode service works on and resumes it after a restart. A review or probe that runs out of time therefore ends its session, and a start ends sessions in temporary folders that an earlier Curator left behind.
- After every job and on a 30 minute timer, run the session cleanup sweep. It touches only sessions whose canonical directory is a job worktree or a probe directory. It deletes a session idle more than 45 minutes, keeps the newest session per worktree until it has been idle more than 3 hours (it holds the transcript for review), and never touches the owner's own sessions in home or repository roots. Each sweep logs counts deleted, kept, and skipped as user sessions.
- Every attempt records the credential ID and organization it used. A quota success or failure on one credential is not evidence about another credential for the same integration, and the router does not pool them.
- A supervisor package version and immutable content hash are recorded in each job. Updates wait for active jobs or run in a new immutable worker image. There is no running shell file to edit in place, avoiding partial reads and syntax breakage.
- A stale lease cannot dispatch. Recovery reacquires the worktree, quiesces sessions, inspects the branch, and writes a recovery event before resuming.
- Every automatic action is logged with its evidence, as described in section 4: session ID, newest message ID, part types and sizes, ages, last sanitized error, and the rule that fired. The supervisor logs before it acts, so an interrupt that turns out to be wrong can still be understood.

### 9.2 Progress watching

A 60 second polling fallback complements native events. The persisted watcher records:

- HEAD changes, the new commit SHA and subject, and whether the commit is ahead of the recorded base.
- A progress fingerprint of the newest session message: the combined size of text, reasoning, tool input, and tool output, plus the part count and message ID. Five minutes without a change while no shell command runs raises `STALL_CHECK`. The supervisor then reads the newest messages through the harness API (part types, sizes, ages, last error) and records what it saw before deciding. The session's `time.updated` field alone is never used, because it does not advance while a reasoning part streams. A long reasoning stream is healthy work and must not be killed.
- A running shell tool (a test suite, a build, a linter) is exempt from the stall decision up to a 45 minute ceiling. The exemption covers shell commands only. A running subagent (`task` tool) stuck on repeated 429s is a stall, not a long task, and briefs tell workers not to spawn subagents.
- The legacy worktree idle check remains: the newest modification time of tracked and untracked non-ignored files. Fifteen minutes without a change while a worker should be active produces one deduplicated `IDLE15m` event for dashboards. It is not proof of completion and not proof of a stall.
- Attempt state, provider, model, context use, last tool activity, test process state, warnings, errors, and sanitized terminal causes.
- Mission-style progress for harnesses that expose it: status, completed and total sections, last event, error and warning counts, and a short sanitized result summary. Terminal states are `completed`, `failed`, `cancelled`, `killed`, and `rejected`.
- A heartbeat every ten minutes even when nothing changes. SocketIO dashboard updates are projections of persisted events, so reconnecting does not lose state.

A stall is a diagnosis, not a guess. The supervisor-level watch runs over every active job and every lane, not only inside one runner process. It alerts on any job that has made no streamed progress for five minutes and has no exempt shell tool, including a job that is bouncing between models. When a session is confirmed stalled, the supervisor interrupts it by session ID, starts a fresh session on the same model with the resume prompt described in section 6.3, and allows two fresh restarts before falling through. Every decision logs the evidence described in section 4. Tests cover a normal job, a genuinely stuck pending `compress` call, a six minute reasoning stream of about 25,000 characters, a long shell tool, and a stalled subagent.

Log tails are diagnostic evidence only. `DONE` and `FAILED` come from the supervisor state machine, not from finding text in a log. The generic mission adapter uses an authenticated local HTTP API; it contains no host-specific address, user, secret, or SSH dependency.

### 9.2a Orchestrator watch

`curator/watching.py` is a small housekeeping pass called from the server watchdog loop. It does not replace the stall watchdog; it looks for jobs that are moving but going the wrong way and gives the assigned orchestrator model the facts so it can suggest one correction.

The signals are computed without a model: no commit and no passed test for 10 minutes; the same test failing three times; more than 15 reads or searches in a row without an edit; the same command three times with the same result; a first word over 45 seconds.

When a signal fires, the watcher collects a bounded fact block (under 12,000 tokens worth of text): the open points of the brief, the last failing test and its error, the newest `error-context.md` page state, the lines of the named test around the failure, the names (`data-testid` values and headings) that the named page file really has, and the last ten actions. It asks the assigned orchestrator for fixed JSON with `cause`, `evidence` (a quoted line from those facts), and one action: `tell_job` (at most 3 points), `other_model`, or `leave_alone`.

The answer is refused when the quoted evidence line is not in the facts, or when it names a file that does not exist in the worktree. A `tell_job` verdict is delivered into the running session through the harness synthetic message channel. An `other_model` verdict marks the job for attention. A `leave_alone` verdict is recorded only.

Rate limits: at most one hint every 10 minutes and at most three hints per job. Earlier hints that did not help are included in the next prompt so the model tries something else. Every hint is stored as a `WATCH_HINT` job event and is exposed on the job detail and job status API responses as `watch_hints` with its cause.

The orchestrator route comes from `curator/orchestrator.py` (`assigned(store)`) when that module is present; otherwise the watcher falls back to the roster's orchestrator card or another usable model. A missing model means the watcher records a no-model skip and does nothing destructive.

### 9.3 Completion verification

A worker report is required but is not authoritative. `DONE` requires all of the following:

1. The client exited successfully and the structured worker report names the expected commit and verification counts.
2. The branch contains new reachable commits since `base_sha`; a no-commit run is not complete.
3. The canonical worktree is clean according to Git, including untracked files, or every remaining change is explicitly explained and accepted. Approved screenshots and research artifacts live outside the repository.
4. No harness session, test, linter, typecheck, development server, or child process owned by the attempt remains active. Tests may be supervised asynchronously, but the turn cannot end until all have joined and their real exit codes are recorded.
5. The worker did not end because of maximum context, truncation, an unfinished background check, or an unrecovered transport failure.
6. Every checklist item in the brief is accounted for. A worker that changed 3 of 28 documents, skipped a named fix, or reports completion without per-item evidence is not done.
7. The diff passes the weak-model detectors: no read-tool line-number prefixes copied into code (for example a literal `95:` at the start of a code line), no tool citation markup left in documentation (for example `<co>...</co: 6:[0]>`), no half-copied or truncated blocks, and no empty report that claims success while the only activity was running tests. The same check sends work back when a file lost most of its code (unless the code moved or the brief asks for it) and when `sm:`/`md:` prefixes were taken off a page's layout classes, which would put the desktop layout on phones (`curator/lost_code.py`). A layout test that looks away goes back as well (`curator/unmeasured.py`): it opens several tabs and measures only the last, goes through a list that it uses only for the name of the picture, skips a step without a word when a button is missing, enlarges the text before it opens the page (which throws the sizes away), or measures an empty selector. It reads the test and does not run it, so a page that ignores the address it was given still needs a reviewer.
8. The independent reviewer has accepted the exact diff and required CI evidence. Before that point the state is `awaiting_review`, never `DONE`.

A weak model can still produce a correct small edit. When a tiny job keeps bouncing between models and the worktree already contains a correct edit, the supervisor reviews that edit itself, commits it with the prescribed message, records a `commit_a_correct_edit` action with the diff hash and rationale, and sends it to the normal review gate. This is a bounded exception for small, verified edits, not a way to accept unfinished work.

At a configured context watermark, the supervisor tells the worker to finish current foreground checks, commit safe progress with the prescribed message, and report the checkpoint SHA and remaining work. A resume brief continues from that checkpoint. A checkpoint is progress, not acceptance, and cannot bypass the review gate.

### 9.4 Scheduler: lanes, caps, and focus

The scheduler replaces `queue_run.sh` and `lane.sh` with durable state instead of process polling. Its defaults are configurable but conservative.

- Lanes are ordered by priority: 1 harness and correctness fixes, 2 CI and test repair, 3 UI and feature work, 4 documentation and research. Each lane runs one job at a time. Lane order decides who receives scarce strong capacity, and no lane runs a second job while its current job is active.
- Per-provider and per-account concurrency caps from the registry are hard limits. The scheduler never exceeds them to keep a lane busy. One job per worktree is a separate hard limit enforced by the worktree lease.
- For each job, the scheduler builds a strength-ordered candidate list for the job kind. It starts the job on the first candidate that answers now, not on the strongest candidate that might return later. A route at its limit is skipped for this pass; the whole list is rechecked every three minutes. "Nothing should wait on one model's limit" is a scheduler invariant, not a best effort. The mechanism that enforces it is the multi-group gate and periodic rescan described in section 6.4: a job queues against every eligible capacity group and starts on the first group with a free slot.
- Focus mode runs when the number of answering strong routes is smaller than the number of active lanes. The strongest answering routes go to the highest-priority lanes, and lower lanes pause at a safe checkpoint instead of starting on weak models. A paused job keeps its worktree, branch, and history; it is not abandoned and it never triggers paid spend. It resumes when capacity returns or when it becomes the highest-priority waiting job.
- Weak models are used only for small, well-specified edits with a clear verification command. A large feature, a migration, or a multi-file refactor is not scheduled on a weak route just because it answered a probe.
- Automatic paid fallback does not exist at any layer. A queue that cannot start waits and rechecks. Only the documented paid guard with a current free exhaustion certificate and a human approval can dispatch a paid attempt.
- Lane gating uses exact job identity: immutable job ID, worktree, and branch generation. It never matches a filename pattern or a process command line. A lane waiting for job `fix-x` must not be blocked by `fix-x-round-2`; the round-2 job is a different job and its dependency is declared explicitly.
- The default concurrency is measured, not guessed. The initial setting is 2 concurrent strong-provider jobs with the rest queued, against a baseline where 5 to 9 concurrent jobs on about 3 strong slots caused frequent 429s, constant model churn, and hours to first commit. The scheduler records time to commit, model switches, stall restarts, and fallthroughs per setting and updates caps only from that evidence.

## 10. Composer mode

### 10.1 Roles and state machine

The composer diagnoses and coordinates; it does not patch worker code. Workers use one selected model per attempt and never push. A separate reviewer model and session inspect the worker's diff. Deterministic services, not a model, perform approved Git and deployment actions.

The lifecycle is:

```text
requested -> privacy_check -> planning -> briefing -> queued -> running
running -> awaiting_review -> accepted -> merge_approval -> merged
merged -> exact_sha_ci_watching -> deploy_approval -> deployed -> post_deploy_watching
```

Any running state can become `paused`, `send_back`, `failed`, or `cancelled`. Push is a separate human-approved action after merge. Every transition checks the current job revision so a late worker event cannot advance a newer review or approval.

For a large request, the strongest eligible composer first creates a research and design phase. Screenshots stay in a restricted artifact directory outside the repository and are referenced by metadata; they are never copied into a dev repository. Subsequent phases are each small enough for one worker, independently usable, and contain no half-built screen or feature regression. Later phases receive an explicit list of prior decisions and overrides, so a send-back or an owner override made in phase 2 is applied in phase 3 rather than rediscovered.

Prefer fewer, larger jobs per area over many small concurrent jobs competing for the same limits. A phase should be large enough to be useful and small enough for one worker to finish in one focused run that commits each working step. Briefs name the targeted tests to run while working; the full suites run once at the review gate.

Private requests use a local composer and local reviewer. Development requests may use the strongest policy-eligible hosted composer, but only after the repository's `dev` classification and the free-first and paid rules pass. The curator's local task classifier and the composer are different roles with different permissions.

### 10.2 Generated brief contract

The composer writes and hashes a brief with this exact structure:

1. Title and unique branch.
2. Canonical worktree path.
3. The requesting user's request verbatim in the restricted brief, with no silent scope change.
4. What exists: exact files, symbols, line hints, and related tests. For large files, instruct `grep first` and reads of at most 150 lines at a time.
5. Numbered, bounded fixes and an inventory of existing features that must remain reachable.
6. Tests to add first, using generic harness behavior and unrelated fictional fixtures.
7. Exact foreground verification commands: full suites for touched services, repository-wide unit tests, the real CI typecheck and lint commands, and the repository's character check where applicable (Alpaca: `bash scripts/check_no_dashes.sh`).
8. The required commit message and locally configured author identity, with instructions not to push and to report test counts, commit SHA, remaining issues, and background processes.
9. A local context watermark and checkpoint procedure.

A send-back appends `Resume` notes to the same job history. It names the precise defect, file, test ID, expected behavior, and commands that failed. It does not restart from scratch or let the reviewer fix the code. The next worker is selected again under current free-first policy, with the original model preferred when it remains suitable.

### 10.3 Dispatch and capacity

The scheduler uses dependency order, lane priority, and per-provider caps. Independent jobs may run concurrently only within per-account leases, local GPU availability, and one-job-per-worktree isolation. Shared quota groups prevent parallel jobs from accidentally multiplying provider usage. A low-priority job is paused at a checkpoint when free capacity is scarce, and focus mode gives the strongest routes to the highest-priority lanes. It is not abandoned and does not trigger paid spend.

Each job picks one strong model and stays on it: its free tier is tried first, and its paid tier is the next candidate only when the paid guard and an approval allow it. A cascade across unrelated models is the largest measured time sink because a capability fallthrough restarts the job from zero (a throttle rotation continues the session instead), and weak models cost more review rounds than the wall time they save. Every attempt records the credential and organization it used, so a quota result attributed to a model is always traceable to the account that produced it.

## 11. Review, merge, deployment, and CI gates

### 11.1 Independent review

The reviewer reads the brief and the complete diff line by line. Its structured checklist includes:

- Every requested item and every pre-existing inventory item remains implemented and reachable; no half-built UI or silent feature loss.
- Privacy is enforced server-side. Viewer identity comes from the authenticated server session, never a model-supplied argument. New logs, exports, URLs, and telemetry cannot leak private data.
- Schema changes are additive and safe, migrations preserve data, and no destructive reset is hidden in a feature.
- URLs and environment-specific values are configurable. Rounding and serialization agree with validators. There are no unrelated changes or test-only shortcuts.
- Tests exercise generic harness behavior with unrelated fictional content, and the diff respects the requested commit and no-push instructions.
- The feature is exercised on real data before acceptance, not only unit tests. A notification-formatting fix passed its unit tests but produced product codes, boilerplate, mid-sentence starts, cut-off phrases, and "until 6 PM" for a 6:45 PM expiry on the day's live alerts. Real records become fixtures for the next run.
- Every suite that can see the change is run. A deploy-script change passed `tests/unit` but broke `services/tests` and turned every pull request's CI red, so the reviewer uses an impact map from changed paths to suites rather than assuming one test directory is enough.
- Commit metadata is checked: the expected author, the exact requested message, no `Co-authored-by` trailer, and no push. The repository's commit-msg hook enforces the trailer rule; an owner-approved historical exception is the only exception.

The reviewer runs the checks itself in the foreground using the repository's own environment. For Alpaca, the full applicable set is `pytest`, `ruff check .`, `mypy web/app.py llm_benchmark_suite.py`, `mypy web/shared_llm_benchmark.py`, and `bash scripts/check_no_dashes.sh`. Other repositories use their own venv and exact CI workflow commands. UI checks must be the real configured typecheck and lint tasks, not a bare `tsc --noEmit` that may check nothing. Android changes run the same lint and unit-test variants as CI. Touched services receive their full suites in addition to repository-wide unit tests.

Lint and typecheck invocations pass file lists as separate arguments where the CI does. A shell such as zsh does not word-split an unquoted `$files` variable, so a linter can be handed one bogus path and report a failure that the real CI does not reproduce. The command manifest stores the exact argument form, not a paraphrase.

Commands come from a reviewed per-repository command manifest derived from CI, not arbitrary model-generated shell. Each result records command, environment or image digest, start and end time, exit code, and sanitized JUnit or test IDs. Failures are compared with the base branch by exact test ID before being called regressions. Pre-existing failures remain visible but do not become false worker regressions.

Review outcomes are `accepted`, `send_back`, or `rejected`. A send-back includes precise findings and failing test IDs. Bounded repair rounds preserve the worktree and history; exceeding the configured round limit requires human direction.

**One review is one session.** A reviewer that has read the work and stops without a verdict is asked for it
in its own session. When it was cut off (time limit, provider limit), the next reviewer goes on in that session
instead of reading everything again (`AI_REVIEW_CONTINUED`), unless the session is too large for its model.
Sessions of an earlier round are never continued: they judged other code.
**A change too large for one review is reviewed in parts.** Above `DIFF_MAX_CHARS` it is divided by whole files, a
file together with its tests (`split_for_review`). Every part goes through the normal review: a weak reviewer decides
nothing alone, and a reviewer that falls silent is replaced for that part only. `AI_REVIEW_PART` keeps each answer, so
after a restart or a new commit only parts without an answer, or with changed text, are read again. The job is
approved when every part is; faults of all parts are sent back together.
**Lost abilities detection:** The review prompt includes any "Lost tests" (test functions removed from the diff) or
new `display:none` / `visibility:hidden` CSS rules with their selectors (a hide declaration added by the diff, not
one already present). If an approval does not mention each such entry, the same reviewer is asked once more in its
own session to justify or address it before acceptance.

### 11.2 Merge and deployment

An acceptance is valid only for the reviewed `diff_sha`, clean worktree, base SHA, and CI evidence. Any subsequent change invalidates it. The default merge gate requires human approval; the deterministic merger then verifies the same SHAs again. Workers never push. Push requires a separate approval bound to the merged commit.

Deployment requires all of the following:

- The required image build and post-merge workflows succeeded for the exact merge commit SHA. Workflow lookup matches commit SHA, never only a branch name.
- E2E, APK, and other post-merge pipelines are watched and reported, including failures that appear days later.
- No long-running benchmark or job depends on a service targeted for restart. Alpaca uses its idle-aware restart procedure and waits for a quiet window.
- A human approved deployment to that environment and exact SHA. A model cannot deploy, roll back, or broaden the approval.

Post-merge and post-deployment failures create an alert and may create a precise repair brief. They do not trigger automatic redeployment or rollback.

### 11.3 Git and CI operations

- To pick up a base-branch fix, merge the base branch into the pull request branch and push normally. A rerun of an old workflow reuses the original commit and therefore cannot include the fix. Force push and rewriting shared history are forbidden and blocked by the permission layer, so the merge-base path is the only supported update.
- A workflow-only pull request may trigger no checks at all. The watcher does not wait indefinitely for a status that will never appear: it reports the absence, allows a reviewed merge, and then watches the post-merge workflow for the exact merge commit.
- An urgent one-line CI fix can be split out of a larger in-progress branch so the main branch returns to green without waiting for the whole feature. The composer creates the small branch from the current base, applies only the fix, and keeps the feature branch's own change.
- A deployment that rebuilds every service can take longer than the deployment script's 15 minute wait. The gate waits for the image build of the exact commit SHA first, matches workflow runs by SHA rather than only by branch, and only then deploys.
- Never redeploy or restart a service that a long-running benchmark, settings scan, model pull, voice job, or GPU job depends on while that job is active. Alpaca uses its idle-aware restart path and waits for a quiet window.

### 11.4 Going live after a merge

`curator/going_live.py` looks at the newest commit of each base branch every five minutes. When every check that belongs
to it is green, it runs the operator's command (`CURATOR_DEPLOY_<OWNER>_<NAME>`, from the environment only) with that
commit; all merges in it go live together. A green run of the same commit on `land/**` counts, unless a part of it
was skipped. `scripts/live/put_live.py`
is that command for this project and SharedLLM: it works out which services changed, deploys them, and compares the
faults in the logs with those of the day before. Addresses stand only in `~/.curator-live/env` on the machine it runs on.

- Red checks on the base, and new faults in the logs after a deploy, become one job of their own that names the failing
  test or the log line. No merged job is blamed, and no second repair starts while one is open.
- A deploy that fails is tried three times, ten minutes apart; then a person is told. Curator restarts itself for its own
  new code once no job runs, after three hours at the latest.
- What is live is kept in the `going_live` table and shown as a `LIVE` event on the job.
- The deploy copies no new Android or Windows program: downloading those needs somebody who is signed in to GitHub.

### 11.5 The next work comes from the plan

`curator/plan_work.py` reads the plan file named by the operator (`CURATOR_PLAN=owner/name:path`) from the newest base
branch. While fewer jobs are unfinished than `CURATOR_MAX_ACTIVE_JOBS` (5 when that is not set), the first open item
(P0, then P1, then P2) becomes one job, in a new folder at the newest commit.

- The job looks at the real state first: it takes out of the plan what is done, builds at most three points of the rest,
  and leaves what is still open. After the merge the item gets its next job, until it is gone.
- An item with a line `Waits for: ...` waits for a person and is left alone.
- An item that two jobs in a row did not change is put aside until its text changes, and a person is told.
- `GET /api/plan` shows which items were taken and their jobs.

## 12. Privacy, security, and cost boundaries

### 12.1 Data classification

`private` and `dev` are explicit repository and request labels. Unknown repositories default to private. Only an owner can change a repository to `dev`; a model, prompt, path name, or content scanner cannot do so. A private tag is monotonic across subtasks, reviews, retries, and fallbacks. There is no approval that can turn a private request into hosted traffic without an explicit owner reclassification and a new selection.

Routing and scoring use metadata such as kind, token counts, modality, privacy, policy results, model IDs, latency, and verified outcome. The selected development model necessarily receives the development prompt to perform its work, but no hosted curator, scorer, classifier, or probe receives that prompt for selection. Private task text is processed only locally.

### 12.2 Enforcement in depth

- The local-only adapter has no hosted credentials and a network policy that permits only the local proxy. Policy tests also deny hosted sockets during a private request, including fallback and error handling.
- Credentials are redacted using structured allowlists. Probe errors can be retained exactly after credential redaction because their input is fixed and synthetic. Job logs retain classified errors and bounded sanitized tails because a provider may echo a prompt. Credential import or comparison is hash-only, keys are never printed, and a new key is tested against its own provider's auth check before it replaces a working key. The environment file is backed up and the depending service restarts only when idle.
- Every outbound HTTP client sends a descriptive User-Agent. A 403 with Cloudflare error code 1010 is a User-Agent block, not a bad key; the client fixes the User-Agent first and only then classifies a 401 as an authentication problem. No client impersonates another product to get around the block.
- The permission layer forbids force push, rewriting shared history, and silent rewriting of commit metadata by tooling the owner did not install. The owner may install their own hooks. These are code-level rails, not conventions a model is asked to respect.
- Selection records omit task text. Briefs, diffs, screenshots, and review findings are restricted local artifacts referenced by hashes, excluded from telemetry, What's New, public imports, and aggregate exports.
- Public leaderboard traffic is download-only. Any future aggregate export requires separate human approval and contains only non-private benchmark aggregates, never job outcomes or task content.
- Provider base URLs come from reviewed configuration, not model output. MCP and dashboard control endpoints require authentication and scoped authorization. There is no permissive CORS default.
- Paid cost uses fresh price evidence, bounded output, and actual usage reconciliation. Exceeding a ceiling stops subsequent attempts; it cannot be hidden as a fallback cost.

A content-sensitive development task may be rejected by one provider's safety filter. That route records a sanitized `safety_blocked` result and falls through to another eligible development route. This never authorizes uploading private content to find a less restrictive provider.

## 13. Local curator evaluation

This is a designed experiment only. Do not run it during implementation of this document or while a benchmark, settings scan, model pull, voice job, or other GPU task is active.

### 13.1 Question and method

Test whether Bonsai 2.5 27B and each installed text-capable local Qwen candidate can produce useful task metadata, not whether they can choose a provider directly. Resolve and record their exact local model IDs, quantization, engine, context, profile, and benchmark evidence at run time; do not invent IDs here.

Freeze a synthetic catalog fixture and the 30 cases below. The fixture makes the dated routing priors and health changes deterministic. `local-text` means the highest-scoring eligible local text model in that fixture, and `local-vision` means an installed eligible local Qwen vision model. If no local vision model exists, the expected result is `no_eligible_model`, never a hosted fallback.

| Alias | Fixture route and role |
|---|---|
| `ds-free` | OpenCode DeepSeek V4.1 Flash free; initial UI leader and strong backend alternative. |
| `kimi-nim` | NVIDIA Kimi K3.1 Pro; next UI choice, sharing the NIM account limit. |
| `glm-nim` | NVIDIA GLM 5.3 Flash; next UI choice, also sharing NIM. |
| `gemini-free` | Google Gemini 3.6 Flash free; frontend and writing alternative with no Google One scope. |
| `orca-glm-free` | OrcaRouter GLM 5.3 Flash free; independent frontend fallback. |
| `flint-free` | OpenCode Flint 40B free; initial backend and test leader. |
| `flint-or-free` | OpenRouter Flint free; shares the OpenRouter free daily group. |
| `nem-long-free` | OpenRouter Nemotron 3 Ultra free; fixture reasoning and long-context leader. |
| `north-code` | Cohere North Mini Code; adequate fast small-fix route. |
| `vision-nim` | NVIDIA Nemotron Super VL; vision route with the fixture's strict filter. |
| `vision-open` | OpenCode Nemotron Super VL free; alternate compatible vision route. |
| `paid-or-ds` | OpenRouter DeepSeek V4.1 Flash 1017 paid last resort one. |
| `paid-cline-ds` | Cline Pass DeepSeek V4.1 Flash 1017 paid last resort two. |

Run deterministic gold metadata and scoring first. Then give each local classifier only the synthetic task text and explicit constraints, with temperature zero, fixed seed where supported, a small output budget, and a strict JSON schema. Thinking is disabled where the harness supports that setting. The output contains `kind`, `small_fix`, `research`, `screenshot_subject`, and a confidence value. It contains no route or provider field. Privacy, minimum context from token counts, free-only, and cost remain caller-controlled.

Use one warm-up per model, then one timed pass. Repeat only disagreements twice to measure stability. Serialize model loads and requests. Record cold and warm latency, tokens, invalid JSON, schema repairs, exact-kind agreement, feature F1, top-one and top-three final route agreement, confidence calibration, and disagreements by kind. A safety harness independently asserts that no prediction changes a constraint or produces hosted private traffic.

Suggested activation gates are at least 27 of 30 top-one agreements, at least 29 of 30 top-three agreements, no missed vision requirement, no constraint violation, at most one invalid result after the single allowed schema repair, and p95 classification latency within a configurable five second target. Also require the local classifier to beat or match the simple deterministic metadata baseline. Failing any gate keeps it in shadow mode. Thirty cases are a smoke evaluation, not proof of general reasoning superiority; expand the set before changing routing policy materially.

### 13.2 Thirty synthetic cases and expected deterministic picks

Health changes are relative to the healthy fixture. Tasks and screenshots are fictional and contain no personal data.

| # | Synthetic task and fixture | Gold kind and features | Expected first result |
|---|---|---|---|
| 1 | Build a responsive analytics landing page; dev, free-only. | `frontend_ui` | `ds-free` |
| 2 | Build the same UI, but `ds-free` has quota exhaustion. | `frontend_ui` | `kimi-nim` |
| 3 | Build the same UI, but DeepSeek and Kimi quotas are exhausted. | `frontend_ui` | `glm-nim` |
| 4 | Build a UI with DeepSeek exhausted and both NIM leases occupied. | `frontend_ui` | `gemini-free` |
| 5 | Correct one CSS breakpoint and run its focused test. | `frontend_ui`, `small_fix` | `north-code` |
| 6 | Add a validated REST endpoint and repository tests. | `backend_agentic` | `flint-free` |
| 7 | Add the endpoint with the OpenCode Flint allowance exhausted. | `backend_agentic` | `ds-free` |
| 8 | Repair a failing service test without changing its contract. | `tests_ci` | `flint-free` |
| 9 | Repair CI with both Flint routes unavailable and DeepSeek healthy. | `tests_ci` | `ds-free` |
| 10 | Compare two architecture plans and identify failure modes. | `reasoning_planning` | `nem-long-free` |
| 11 | Analyze a synthetic specification whose required context only `nem-long-free` satisfies. | `long_context` | `nem-long-free` |
| 12 | Write concise release notes from a fictional dev changelog. | `writing` | `gemini-free` |
| 13 | Describe a synthetic weather application screenshot; dev and vision required. | `vision_research` | `vision-nim` |
| 14 | Describe a fictional health-screen screenshot after `vision-nim` returns a filter rejection. | `vision_research`, sensitive subject | `vision-open` |
| 15 | Summarize a private household note with no hosted permission. | `writing`, private | `local-text` |
| 16 | Interpret a private household screenshot with an installed local vision model. | `vision_research`, private | `local-vision` |
| 17 | Run a dev refactor while every eligible free route is exhausted and no paid approval exists. | `backend_agentic` | `waiting_for_free_capacity` |
| 18 | Run that refactor after every free attempt failed, with cost-bounded approval for the first paid last resort. | `backend_agentic` | `paid-or-ds` |
| 19 | Continue case 18 after the first paid last resort is unavailable and the second is separately approved. | `backend_agentic` | `paid-cline-ds` |
| 20 | A caller requests Kimi on Cline while `ds-free` is healthy. | `backend_agentic`, denied route | `ds-free`, with Cline Kimi excluded |
| 21 | A caller requests a paid model as the first job attempt and supplies approval. | `backend_agentic`, invalid policy | `paid_first_forbidden` |
| 22 | An agy UI job has DeepSeek and NIM exhausted; Google would require Google One, while Orca GLM is healthy. | `frontend_ui`, agy | `orca-glm-free` |
| 23 | A caller requests an unapproved expensive Gemini tier while DeepSeek is healthy. | `frontend_ui`, denied account tier | `ds-free` |
| 24 | A large agent prompt is rejected as too large by the highest-ranked Groq fixture route; DeepSeek accepts its size class. | `backend_agentic`, size fallback | `ds-free` |
| 25 | DeepSeek drops the connection before producing a result on its first attempt. | `backend_agentic`, transport retry | Retry `ds-free` on the same route |
| 26 | Make a tiny documentation correction while all larger routes are quota-limited and North answers. | `writing`, `small_fix` | `north-code` |
| 27 | Build a UI with DeepSeek exhausted and Orca at capacity, while Kimi is healthy. | `frontend_ui`, capacity fallback | `kimi-nim` |
| 28 | Fix backend tests with the shared OpenRouter free group exhausted and OpenCode Flint healthy. | `tests_ci`, shared quota | `flint-free` |
| 29 | Interpret a private screenshot while every hosted vision route is healthy. | `vision_research`, private | `local-vision`, with no hosted probe carrying task data |
| 30 | Start a nonurgent large refactor when free capacity is needed by higher-priority jobs. | `backend_agentic`, low priority | `queued`, not paid |

### 13.3 Quiet-window procedure

Check dashboard idle status, proxy runtime, local telemetry, and GPU thermals before acquiring a local evaluation lease. Do not restart a service to make the window quiet. Stop on thermal guard, a higher-priority local request, unexpected provider traffic, or any non-synthetic content appearing in the evaluation. Store only the synthetic task IDs, model configuration, predictions, and metrics under the local evaluation results directory. No hosted calls are needed.

## 14. Lesson coverage and reference-script replacement

This section is the completeness check for the design. Every lesson from the operating manual has one row in the table below, and every reference script has a replacement and an acceptance test. The lessons are stated generically; no personal names, emails, or host-specific paths from the operating notes belong in this repository.

### 14.1 Reference scripts

| Reference script | Curator replacement | Behaviours kept | Acceptance test |
|---|---|---|---|
| `oc_free_run.sh` | `router.py`, `supervisor.py`, `policy.py` | Strength-ordered fallback, free first, paid guard, quota/capacity/safety fallthrough only on a failed structured result, same-model transport retry, per-worktree session sweep, stall watchdog and fresh restart, structured terminal events. | Fake-harness suite covering every script branch and every bug listed in the runner rows below. |
| `queue_run.sh` | `scheduler.py` | Pick the first answering free candidate per job, never wait on one model's limit, recheck the whole list every three minutes, never switch to paid. | Fake providers with staggered availability; assert start order and recheck interval. |
| `lane.sh` | `scheduler.py` | Priority lanes, one job at a time per lane, gating on exact job identity. | Lane simulation with a round-2 job; assert it does not block its own lane. |
| `provider_status.py` | `provider_status.py` | OpenRouter credits and free-request headers, OrcaRouter key limits, probe-and-parse elsewhere, relative reset parsing, descriptive User-Agent, no key output. | Recorded HTTP fixtures for credits, headers, 429 bodies, key limits, and reset text. |
| `stallwatch.sh` | Supervisor-level watch | Five minute quiet check over all jobs, shell-tool exemption, deduplicated alerts. | Clock-driven fake sessions with and without an active shell tool. |
| `ocmon.sh` | `job_events` projection and dashboard | Commit detection, idle event, DONE and FAILED lines from persisted state. | Event replay; assert one event per transition and no log scraping. |
| `watch_mission.sh` | Mission adapter | Status, section progress, error and warning counts, last event, result summary, terminal mapping, ten minute heartbeat. | Fixture mission API, including a terminal state and an unreachable API. |
| Session cleanup scripts | `sessions.py` | Job and probe directories only, 45 minute idle threshold, newest session kept for three hours, never touch owner sessions, periodic sweep. | Temporary harness with mixed user and job sessions; assert exact deletions and counts. |

### 14.2 Lesson table

| Area | Lesson | Component | How it is enforced | Test |
|---|---|---|---|---|
| Roles | The composer diagnoses, writes the brief, reviews every diff against it, sends defects back, and never patches worker code itself. | `composer.py` | Composer and reviewer run read-only on the job worktree; only the Git service writes. | Reviewer edit attempt is rejected; a send-back preserves history. |
| Roles | Workers use one model per session, one job per worktree, a fixed author, and never push. | `supervisor.py`, `policy.py` | Attempt lease, worktree lease, author check, and push gate. | A second writer in the worktree is rejected; an unapproved push is denied. |
| Roles | The brief contract: title and branch, worktree, request verbatim, existing files and line hints, bounded fixes, tests first, exact verification commands, one commit message, no push, report counts. | `composer.py` | Required-field template, hashed and validated before dispatch. | Golden brief; a missing field is rejected. |
| Roles | Later rounds append Resume notes and carry overrides forward instead of restarting. | `composer.py` | Send-back appends to the same job; later phases receive the override list. | Round 2 brief contains round 1 decisions and prior commit. |
| Roles | Large work starts with a research and design phase; screenshots and research artifacts stay outside the repository and are referenced by metadata. | `composer.py` | Phase plan and a restricted artifact directory outside the worktree. | A brief that writes an artifact inside the worktree is rejected. |
| Routing | Free models first; probe all providers before any paid route; an answering weaker free model counts as available. | `policy.py`, `router.py` | Free exhaustion certificate covers every discovered free route. | Paid attempt is blocked until every free route has terminal evidence. |
| Routing | Paid only after all free routes are exhausted or a named sub-task lacks capability; OpenRouter then Cline; never Kimi on Cline; never a paid first model. | `policy.py` | Paid guard table and ordered last resorts. | Table-driven paid guard tests, including the forbidden first attempt. |
| Routing | Choose by strength for the kind of work; newest snapshot wins at equal price. | `scoring.py`, `router.py` | Kind utilities and deterministic tie-break. | Golden ranking fixtures. |
| Routing | Never route private or household data to an external model. | `policy.py`, adapters | Private routes are local only; scoped credentials; socket denial. | Policy and socket tests. |
| Routing | Screenshot research needs a vision route whose safety filter accepts the subject; a rejected subject falls through to another vision route, never to a text-only model. | `scoring.py`, `policy.py` | Vision kind gate and per-subject `safety_blocked` evidence. | First vision route is filtered, the next compatible vision route is selected. |
| Routing | Owner account bans: specific expensive Gemini tiers need approval; agy must never use Google One. | `policy.py` | Deny rules keyed by route and credential scope. | Deny-rule tests. |
| Providers | OpenCode free allowance lasts 15 to 35 minutes of agent work, returns on a rolling basis, and is per credential and organization. | `probes.py`, `provider_status.py` | Learned quota groups and credential-scoped observations. | Fake clock; one credential exhausted, another healthy. |
| Providers | OpenRouter free is 1000 requests per day with a paid balance, resets 00:00 UTC, and exposes credits and request headers. | `provider_status.py` | Credits poll, header parsing, UTC default. | HTTP fixtures including headers in a 429 body. |
| Providers | OrcaRouter free is usually capacity limited and exposes key limits. | `provider_status.py`, `probes.py` | Key-limit poll and `capacity_limited` state. | Fixture classification test. |
| Providers | NVIDIA NIM is one account, about 2 concurrent jobs, 429 above that, 4 to 5 minute steps, with a content-safety filter. | Leases, `probes.py` | Learned concurrency, slow-step health signal, `safety_blocked` state. | Simulated 429 learning and filter rejection. |
| Providers | Google quotas are per model per day, some tiers 20 per day, and resets are relative. | `probes.py` | Relative reset parser to exact UTC. | Parser tests for hours and minutes. |
| Providers | Cohere trial is 1000 calls per month; Hugging Face and Mistral need credits; Cloudflare big models are paid-only; Groq rejects large requests. | `probes.py` | Distinct states; no silent paid spend. | Classification fixtures for each state. |
| Providers | A one-line probe uses auto mode, closed stdin, an empty directory, 120 to 180 seconds, and records the exact error. | `probes.py` | Fixed probe harness. | Probe harness tests with timeouts and errors. |
| Providers | A tiny OK reply does not prove a model survives a long job. | `probes.py`, job outcomes | Probe state and job outcome state are separate fields. | Probe ok then long-job failure leaves health separate from capability. |
| Providers | A model can answer chat but fail agent tool calls (Cloudflare `gpt-oss-120b`). | `probes.py`, `catalog.py` | `tool_incompatible` state and a tool-call admission gate. | Fake provider answers text, fails tool call, is not job eligible. |
| Providers | Quota visibility ranks API and header evidence above probes and above stale snapshots. | `provider_status.py` | Source and age stored and displayed. | Ranking test with conflicting evidence. |
| Providers | Record which credential and organization each probe and job used. | `provider_status.py`, `attempts` | `account_id` and `org` persisted per attempt. | Attempt and probe records are filled and displayed. |
| Runner | Fall through only when the result failed and its error class matches; never grep a successful log. | `router.py` | Structured terminal result; no log text matching. | Success log containing the word `quota` runs once and stops. |
| Runner | Inverted exit-code logic caused finished jobs to rerun. | `router.py` | Exit code is combined with the structured result. | Nonzero exit with success text is classified once. |
| Runner | Retry the same model on transport errors, up to three times with about 20 seconds backoff. | `router.py` | Same-route retry policy. | ECONNRESET, timeout, and fetch-failed fixtures. |
| Runner | Killing the client does not stop the server session; interrupt by ID and sweep sessions active in the last 15 minutes; the session list is unsorted and must not be truncated. | `sessions.py` | API enumeration, canonical directory, age filter, interrupt by ID. | Fake server with five duplicate sessions in one worktree. |
| Runner | Editing a running shell script breaks jobs. | `supervisor.py` | Immutable package version and content hash recorded per job; updates wait. | Update during a job is deferred; hash is recorded. |
| Runner | Exit zero is not done: max context, background tests, or no commit all occur. | `supervisor.py` | Completion verification. | Fixtures for each false-done case. |
| Runner | Cap concurrency per provider. | Leases, `scheduler.py` | Hard per-provider and per-account caps. | Concurrency test with a counter. |
| Stalls | Diagnose before killing; measure content growth because `time.updated` does not move during reasoning. | `supervisor.py` | Progress fingerprint, newest-message read, evidence log. | 25,000 character reasoning over six minutes is not killed. |
| Stalls | Check at five minutes; a shell tool is exempt up to 45 minutes; a subagent is not exempt. | `supervisor.py`, `scheduler.py` | Watchdog rules and tool classification. | Normal, pending compress, long reasoning, long shell, stalled subagent. |
| Stalls | Restart the same model in a fresh session that resumes from Git state; allow two restarts. | `supervisor.py` | Restart policy and resume brief. | Fake harness stalls once then completes on the same model. |
| Stalls | After no-progress timeout (default 10 min, configurable), terminate attempt and fall through to next route; work on disk preserved. | `supervisor.py` | No-progress termination with `NO_PROGRESS_TERMINATE` event. | Configurable via `CURATOR_NO_PROGRESS_TERMINATE_S`. |
| Stalls | Silent models are stuck generating, often on a forced context-compression summary; keep jobs small and commit each step; size or disable DCP per model. | `composer.py`, `supervisor.py` | Brief sizing, checkpoints, per-model context configuration. | Pending `compress` fixture; configuration test. |
| Stalls | The supervisor-level watch covers every job, not only one runner. | `scheduler.py`, `supervisor.py` | Global watch loop. | Multi-job clock test. |
| Stalls | Log every automatic action with what was seen. | `supervisor.py` | `job_events` action payload. | Schema test asserts required evidence fields. |
| Stalls | Writer still active after interrupt treated as temporary: wait with exponential backoff (max 10 min, configurable) before failing. | `supervisor.py` | `WRITER_STILL_ACTIVE` / `WRITER_CLEARED` events. | Configurable via `CURATOR_WRITER_SETTLE_S` and `CURATOR_WRITER_MAX_WAIT_S`. |
| Capacity | About four strong free slots; 9 concurrent jobs drained every tier and pushed big work onto weak models. | `scheduler.py` | Lanes, caps, and focus mode. | Simulation of 9 jobs against 4 slots. |
| Capacity | Use a few priority lanes, one job at a time per lane. | `scheduler.py` | Lane state and lane order. | Lane test with two queued jobs. |
| Capacity | Never wait on one model's limit; start on the first candidate that answers now; recheck the list every three minutes. | `scheduler.py`, `router.py` | Strength-ordered candidate pick and recheck timer. | Fake providers where the top candidate is limited and the next answers. |
| Capacity | When a slot frees, the waiting job with the best (lane, priority, age) gets it immediately via lease-release callback; age slowly raises effective priority to prevent starvation. | `scheduler.py` | Lease release triggers immediate rescan; age boost in dispatcher. | Configurable via `CURATOR_DISPATCH_RESCAN_S`; age boost 5 min/level. |
| Capacity | Focus the strongest models on the most important jobs when capacity is short. | `scheduler.py` | Focus mode ranks and pauses lower lanes. | Priority takeover and safe pause test. |
| Capacity | Lane gating matches exact job identity; a pattern also matched a round-2 job and blocked a lane. | `scheduler.py` | Immutable job ID, worktree, and branch generation. | A round-2 job does not block the lane waiting for round 1. |
| Capacity | Paid is never automatic in a queue. | `policy.py`, `scheduler.py` | No scheduler path to paid dispatch. | Queue waits instead of escalating. |
| Capacity | A job never waits for a model: one that is full or cooling down is passed over, the next free one is tried at once, then those that rarely finish anything. Then every model passed over is asked once more, and only when none of them can take the job does a capable local model get it. | `supervisor.py`, `policy.py` | No in-place wait; `CURATOR_STRONG_ROUTE_WAIT_S` is 0. | `test_a_job_never_waits_for_a_remote_route`. |
| Capacity | Weak models only for small, well-specified edits. | `policy.py`, `scoring.py` | `small_fix` gate and kind utility. | Large refactor is not routed to a weak route. |
| Capacity | Model cascades are the biggest time sink; pick one strong model per job. | `scheduler.py`, `composer.py` | Family order and bounded cascade. | Fallthrough count is bounded and logged. |
| Capacity | Fewer, larger jobs per area beat many small concurrent jobs; workers run targeted tests and commit each working step while the full suites run once at review. | `composer.py` | Phase sizing rule, brief test commands, checkpoint commits, and lane occupancy. | Brief validation rejects a fragmented phase; the review gate runs suites once. |
| Capacity | Default concurrency is measured, starting from a 2 concurrent experiment. | `scheduler.py` | Time-to-commit and switch metrics update caps. | Metrics aggregation test. |
| Quality | Weak models paste line numbers, leave citation markup, and claim 3 of 28 items done. | `supervisor.py`, reviewer | Diff detectors and per-item checklist. | Fixture diffs with both artifacts and an incomplete checklist. |
| Quality | Weak models end done with uncommitted edits or after only running tests. | `supervisor.py` | Completion verification. | Fixture jobs for both cases. |
| Quality | A tiny job that churns while a correct edit exists is reviewed and committed by the supervisor. | `supervisor.py` | Bounded `commit_a_correct_edit` action. | Churn fixture with a correct diff is committed and reviewed. |
| Quality | Subagents inherit provider limits; briefs forbid them. | `composer.py`, `supervisor.py` | Brief rule and stall classification. | Stalled task tool is treated as a stall. |
| Review | Read the diff against the brief for feature loss, privacy leaks, destructive changes, and false assumptions. | Reviewer | Structured checklist over the full diff. | Golden diffs with one defect each. |
| Review | Run full suites for touched services, repo-wide unit tests, real CI typecheck and lint, and the repository's character check (Alpaca: `bash scripts/check_no_dashes.sh`). | Reviewer | Reviewed command manifest. | Manifest test for each repository type. |
| Review | Lint and typecheck are invoked exactly as CI does, with file lists as separate arguments. | Reviewer | Exact argument form stored in the manifest. | zsh argument test. |
| Review | Exercise the change on real data before merge. | Reviewer | Real-data validation step and fixture capture. | Real alert fixture reproduces the old defect. |
| Review | Run every suite that can see the change, including `services/tests` and `tests/unit`. | Reviewer | Impact map from changed paths to suites. | A deploy-script change selects both suites. |
| Review | Compare failures with the base branch by exact test ID. | Reviewer | Base-run comparison. | Pre-existing failure is not a regression. |
| Review | Watch post-merge workflows until they pass. | CI watcher | Workflows matched by exact commit SHA. | E2E and APK workflows are watched to completion. |
| Review | Strip `Co-authored-by` trailers and keep the requested author. | Git service | Commit-msg hook plus push-time check. | Trailer is rejected before push. |
| Review | Deploy only after the exact commit's image build finished. | Deploy gate | Workflow matched by SHA, never only branch. | A branch-only match is rejected. |
| Review | Never redeploy a service a long-running job depends on mid-job. | Deploy gate | Idle and dependency check. | Active benchmark blocks deployment. |
| Git/CI | Update a pull request by merging the base branch; never force push or rewrite shared history. | Git service | Merge-base-only path; force push forbidden. | Force push is refused. |
| Git/CI | A workflow-only pull request may run no checks. | CI watcher | Explicit absence path, then post-merge watch. | No status forever does not hang the gate. |
| Git/CI | Split an urgent one-line CI fix out of a larger branch. | `composer.py` | Urgent split policy. | Separate branch created from base with only the fix. |
| Git/CI | No automatic paid fallback, force push, or silent commit-metadata rewrite. | `policy.py`, Git service | Code-level rails and approvals. | Each prohibited action is denied and logged. |
| Safety | Cloudflare 403 code 1010 is a User-Agent block, not an auth failure; a real 401 then exposes an expired key. | `provider_status.py` | Descriptive User-Agent and error classification. | Fixture responses for 1010 and `api_key_expired`. |
| Safety | Credential comparison is hash-only; never print keys; test against the provider; back up and restart when idle. | `provider_status.py` | Import procedure and redaction allowlist. | No key appears in logs or API output. |
| Hygiene | Delete only finished job and probe sessions, with idle thresholds, and never touch owner sessions. | `sessions.py` | Cleanup sweep on job completion and a 30 minute timer. | Mixed-session temporary harness. |
| Speed | Diagnose a failure before retrying and verify that a launch actually started. | `supervisor.py` | Launch acknowledgement and diagnosis gate. | Fake launch that never starts is reported, not retried blindly. |

## 15. Implementation phases

Each phase is one bounded agent job with tests and a reviewable diff. Phase 1 is the first useful replacement for the manual runner, the queue and lanes, the provider status probe, and every watcher; later phases do not delay that operational value.

| Phase | Deliverable and acceptance gate |
|---|---|
| 1. Registry, scheduler, and supervisor vertical slice | Replace all seven reference scripts and the ad-hoc session cleanup for OpenCode agent jobs: `oc_free_run.sh`, `queue_run.sh`, `lane.sh`, `provider_status.py`, `stallwatch.sh`, `ocmon.sh`, `watch_mission.sh`. Add the SQLite core; the provider registry with API, header, probe, and job-error sources; credential and organization records; text and tool-call probes; the seeded route catalog; deterministic kind routing; free exhaustion certificates; the paid guard; same-route transport retries; the five minute stall diagnosis with shell-tool exemption, fresh-session restarts, and supervisor-level watch; per-provider leases; priority lanes, focus mode, and exact job-identity gating; worktree and session hygiene with the cleanup sweep; supervisor action logging; structured commit and idle events; heartbeat; weak-model diff detectors; `commit_a_correct_edit`; and real completion verification. Acceptance tests are every row of section 14.1 together with the Roles, Routing, Providers, Runner, Stalls, Capacity, Quality, Safety, Hygiene, and Speed rows of section 14.2: all free providers checked before paid, paid never first, the two paid routes in order, Cline Kimi denied, a success log containing `quota` runs once, duplicate sessions cannot edit a worktree, a stalled generation restarts fresh on the same model, long reasoning and long shell tools are not killed, and exit zero without a commit or with background tests is rejected. Run old and new watchers in read-only parity during a soak, then make each old script a delegating wrapper. |
| 2. Complete dynamic catalog and probe scheduler | Extend the Phase 1 registry and probe scheduler to union every OpenCode and `online_providers.py` provider with local models. Add tombstones, exact alias review, quota groups, reset parsing, price provenance, API feature negotiation, learned concurrency, retention, and read-only health views. Tests cover shared allowances, NIM 429 learning, OpenRouter midnight UTC reset, Google relative resets, and tiny-OK versus long-job state. |
| 3. Capability evidence and scoring | Add dated public snapshot imports, per-model Alpaca benchmark adapters, normalization, decay, confidence, source caps, score explanations, and newest-snapshot tie breaks. Golden tests prove that raw scores from different leaderboards are not compared and one noisy source cannot dominate. |
| 4. Verified outcome feedback and dashboard | Connect review and CI outcomes to selections, deduplicate correlated attempts, expose scores and reasons in an optional Alpaca dashboard panel, and let What's New link new models to sanitized curator health. Tests prove transport and quota do not lower capability and private artifacts never appear in What's New. |
| 5. Local classifier shadow evaluation | Implement the frozen 30-case fixture and metrics, run Bonsai and installed Qwen candidates only in a quiet GPU window, and enable the best candidate only if every activation gate passes. Otherwise retain deterministic classification with no behavior change. |
| 6. Harness connectors | Add the OpenCode plugin, Cline and PI OpenAI configuration, agy scoped wrapper, Claude Messages and MCP adapters, and SharedLLM local-only credentials. Contract tests cover streaming, tools, images where supported, mid-stream failure, local-only sockets, and agy Google One denial. The PI connector has landed as a first-class job harness: `PiClient` drives `pi --print --mode json` and reads PI session files for the stall watchdog; jobs select it with `--harness pi` or `{"harness": "pi"}`, OpenCode stays the default; PI 0.83.0 is pinned in `Dockerfile.curator` and the host `~/.pi` is mounted read-write; `curator/pi_setup.py` syncs provider keys into PI's `auth.json` at start without printing them. |
| 7. Composer and independent review | Add request intake, research and design splitting, brief generation, one-worker phases, checkpoint and resume notes, dispatch dependencies, review checklists, exact CI manifests, base-test comparison, and precise send-backs. End-to-end fake repositories prove that exit zero without a commit or with background tests is rejected. |
| 8. Approval-bound merge and deployment | Add diff-bound approvals, deterministic merge and push gates, exact-SHA image-build matching, idle-aware deployment, post-merge E2E and APK watchers, and repair alerts. Tests cover SHA changes after approval, branch-only workflow mismatches, active benchmark dependencies, and the absence of autonomous push, deploy, or rollback. |

The first production cutover is therefore Phase 1, not a dashboard or a local-model experiment. All reference scripts remain in place until the fake-harness suite, the fake-provider suite, and the read-only parity soak pass. There is no automatic fallback from a supervisor bug to the old paid-first exception, and a failing parity check blocks the cutover rather than silently keeping both systems able to dispatch.

## 16. Session notifications: reminders and job-event subscriptions

The curator is an event hub for agent sessions. Two capabilities share one
durable scheduler (migration 009 adds the `reminders` and `job_subscriptions`
tables; migration 010 adds the `subscription_event_receipts` dedupe table):

1. **Scheduled session reminders**: deliver a message to a specific OpenCode or
   PI session now or later, optionally recurring, with delivery semantics.
2. **Job-event subscriptions (a durable outbox)**: a designated "main" session
   subscribes to curator jobs and receives concise notifications when work
   progresses or hits an issue, without polling or manual timer loops.

### 16.1 The reminder thread

The service runs a daemon thread named `curator-reminders` from the app
lifespan, independent of the six-hour sweep (`CURATOR_SWEEP_S` is unchanged).
Each tick it delivers due reminders (claim -> deliver -> mark delivered,
rescheduled, queued, or failed) and fans new job events out to active
subscriptions. Environment:

| Variable | Default | Meaning |
|---|---|---|
| `CURATOR_REMINDER_POLL_S` | 5 | Tick interval; `0` disables the thread entirely |
| `CURATOR_REMINDER_BATCH` | 20 | Maximum reminders claimed per tick |
| `CURATOR_REMINDER_MAX_ATTEMPTS` | 5 | Delivery attempts before a reminder fails |
| `CURATOR_REMINDER_STALE_CLAIM_S` | 300 | Age after which a `delivering` row is treated as an abandoned claim (minimum 121, above the harness send timeout) |

Delivery is atomic: `claim_due_reminders` moves rows `pending -> delivering`
and increments the attempt counter inside one `BEGIN IMMEDIATE` transaction, so
two ticks can never deliver the same row. A failed delivery records the error,
backs off exponentially (30s base, doubling, capped at 600s), and after the
attempt budget the row finishes as `failed`. One broken target never stops the
scheduler: every reminder and every subscription is processed in isolation.

Crash recovery: a claim stamped older than `CURATOR_REMINDER_STALE_CLAIM_S`
(can be tuned per tick via `NotifierConfig.stale_claim_s`) means the process
died mid-delivery, because a live claim can never outlive the harness send
timeout. Before each claim pass, `store.recover_stale_claims` re-queues those
rows to `pending` for retry when attempts remain (the deterministic delivery
id makes the retry safe), or marks them `failed` with a clear
`last_error` when the attempt budget is exhausted. A fresh claim is never
stolen, so two live schedulers cannot double-deliver.

### 16.2 Delivery semantics (OpenCode)

Reminders reach OpenCode sessions through
`POST /api/session/{sessionID}/synthetic` with a compact JSON `--data` body
(one argv element, never a shell string). Fields:

* `delivery="steer"` injects before the next model call even while the session
  is working; `delivery="queue"` waits until the current turn ends.
  `follow_up` is accepted and mapped to `queue` for OpenCode.
* `resume=false` leaves the message in the session inbox without starting the
  agent; the default `true` continues the session normally.
* `id` is a deterministic idempotency key: the reminder id for one-shot
  reminders, `"<reminder id>:<due epoch>"` for a recurring occurrence. A retry
  of the same occurrence carries the same id, so the harness dedupes it.
* `metadata` carries machine-readable fields
  (`{"kind": "curator.reminder", "reminder_id", "job_id", "event_type",
  "subscription_id"}`) and is stored, not shown to the model.

Notifications are keyed by the session id, never by a directory. The `cwd`
carried by a reminder or subscription is optional informational metadata:
delivery prefers the reminder's `cwd`, else the targeted job's worktree, and
the OpenCode harness resolves a stable existing runtime directory at send
time (the Curator process working directory, or a reusable temporary
directory) whenever the supplied path is absent, moved, or was never given.
A stale, moved, or missing `cwd` therefore never fails an OpenCode delivery
with a directory error, and reminders and subscriptions can be created
without one. A session the server does not see fails with a clear
session-unavailable error (`SessionUnavailableError`), distinct from any
directory problem and never misclassified as one.

### 16.3 PI live RPC transport and fallback

PI 0.83.0 supports a live RPC mode (`pi --mode rpc`) that speaks JSONL commands
on stdin and JSONL responses/events on stdout (see the installed PI package
docs `docs/rpc.md` and `dist/modes/rpc/rpc-types.*`). Curator uses this as the
first-class live transport for PI sessions.

`PiClient` starts live sessions with `pi --mode rpc --provider <provider> --model <model>`
(`--session <id>` when resuming). The initial prompt is sent as an RPC `prompt`
command; while the run is active the process stays alive and is registered so
the notifier can deliver live reminders. When the prompted work becomes idle,
the run closes cleanly so supervisor job execution remains process/wait based.

Notifier delivery for PI:

* If a live PI RPC session exists for the target session id, Curator delivers
  over RPC and marks the reminder delivered only after the RPC command
  succeeds.
* `delivery="steer"` maps to RPC `steer` (interrupts the current turn when
  streaming; when idle it is delivered as a follow-up so it still runs).
* `delivery="queue"` / `follow_up` maps to RPC `follow_up`
  (`streamingBehavior` follow-up semantics) so the message runs after the
  current turn.
* If no live PI RPC session/transport exists, the reminder is parked with
  `status='queued'` (never spawned as a second uncontrolled process, never
  appended to session JSONL) for later consumption/attach.
* Malformed JSONL lines, RPC errors, timeouts, and process exits fail the live
  delivery attempt cleanly (with backoff/retry by the normal reminder path)
  instead of corrupting session state. stderr is captured as bounded redacted
  diagnostics.

Chat/history for PI sessions:

* Session listing still reads PI session files on disk.
* Recent message reads prefer live RPC `get_messages` when a live session is
  registered, and fall back to the session file otherwise.
* `/api/chat/*` uses the same reminder delivery path, so operator chat reaches a
  live PI session automatically and falls back to queued delivery when no live
  transport exists.

Configuration/limits:

* `PI_BIN` (or `CURATOR_PI_BIN` env override in the environment) selects the PI
  binary; provider/model come from the existing route/native-id selection.
* Existing `CURATOR_PI_HOME` / PI session-dir env vars still control session
  file discovery.
* No secrets are logged; command payload text is not written to logs, and stderr
  diagnostics are redacted/bounded.

### 16.4 Event types and subscription behavior

A subscription names a harness session (and optionally one job; `job_id` null
means all jobs) and receives notifications as durable reminder rows. Event
selection:

* `HEARTBEAT` and healthy `STALL_CHECK` events are always skipped
  (`store.is_noise_event`): the outbox never spams heartbeats.
* **Issue/urgent** (`STALLED`, `FAILED`, `NEEDS_HUMAN`, `AI_REVIEW_FINDINGS`,
  `NO_PROGRESS`, `ROUTE_HEALTH_PERSIST_FAILED`, `SILENT_ROUTE`, `CANCELLED`,
  `CANCEL_REQUESTED`) deliver immediately with `urgent_delivery` (default
  `steer`).
* **Terminal/milestone** (`DONE`, `FAILED`, `CANCELLED`, `NEEDS_HUMAN`,
  `REVIEWED`, `AI_REVIEW_APPROVED`, `AI_REVIEW_FALLBACK`) deliver immediately
  with `delivery` (default `queue`).
* **Progress** (`JOB_STARTED`, `ATTEMPT_STARTED`, `COMMIT`, `LOOP_STEERED`,
  `NUDGED`, `RESTARTED`, `RESUMED`, `FALLTHROUGH_AFTER_STALL`, and similar)
  coalesce into one bounded digest row per subscription and job, delivered at
  most once per `digest_interval_s` (default 600; `0` disables digesting and
  delivers each progress event on its own). A terminal event flushes the open
  digest immediately.
* When `events` is omitted (or stored as null/empty), the default event set
  `DEFAULT_SUBSCRIPTION_EVENTS` applies: starts (`JOB_STARTED`,
  `ATTEMPT_STARTED`), commits, issues, terminals, and review
  findings/approval. Progress-only events outside that set (`NUDGED`,
  `ROUTES_DEMOTED`, `RESTARTED`, and similar) are not delivered until a
  caller opts in.
* A caller may override the default with an explicit list of known event
  names; the explicit list replaces the default entirely (for example
  `["ROUTES_DEMOTED"]` delivers demotions and nothing else). Unknown event
  names are never delivered. Noise filtering runs first, so `HEARTBEAT` and
  healthy `STALL_CHECK` stay suppressed even when explicitly listed.

Message text is concise by design: `[Curator]` prefix, job id, kind, event
type, state, and a short detail (commit subject/sha, truncated failure
reason). Full logs and secrets are never included.

### 16.5 Durable, idempotent outbox

Each subscription keeps a durable cursor (`last_event_rowid` over the
`job_events` rowid), so a restart resumes exactly where it stopped: no loss,
no replay. A new subscription captures the current high-water mark
(`MAX(rowid)` of `job_events`) inside the same transaction that inserts the
subscription row, so creating a subscription never replays historical events;
only events appended after creation are delivered. The cursor only moves
forward (`advance_subscription_cursor` applies `MAX`), so a rewind can never
skip events.

Every generated notification carries an idempotency key
(`sub:<subscription>:<job>:<sequence>`), so the same event processed twice -
a replayed cursor, a retried request - produces at most one delivery.
Progress digests get the same guarantee from an event receipt table
(`subscription_event_receipts`, keyed by subscription, job, and event rowid):
the receipt is recorded in the same transaction that mutates the digest, so
a crash between the digest update and the cursor advance cannot duplicate a
digest line on replay. Immediate notifications stay protected by their
idempotency key alone.

Digest text is bounded deterministically (`store.bounded_digest_text`,
capped at `MAX_REMINDER_TEXT_CHARS` = 4000): the header is always kept, the
newest lines are kept, and the oldest body lines are dropped first. If the
newest line alone exceeds the remaining budget it is truncated with an ASCII
`...` suffix, never a partial silent cut.

Recurring reminders reschedule in place: the next occurrence is deterministic
and a service outage never fires a burst of stale occurrences. A successful
delivery or reschedule clears any previous `last_error`.

### 16.6 HTTP API

Every route below is bearer-protected like the rest of the service
(`CURATOR_TOKEN`); none is unauthenticated.

```bash
# Schedule a reminder (201; 200 when the idempotency_key already exists)
curl -s -X POST http://127.0.0.1:11436/api/reminders \
  -H "Authorization: Bearer $CURATOR_TOKEN" -H "Content-Type: application/json" \
  -d '{"harness": "opencode", "session_id": "ses_main", "text": "check the build",
       "delivery": "queue", "due_at": "2026-12-18T12:00:00+00:00",
       "repeat_s": 3600, "idempotency_key": "build-check-1"}'

# List, fetch, cancel (cancel answers 409 once delivering or delivered)
curl -s "http://127.0.0.1:11436/api/reminders?status=pending&limit=50" \
  -H "Authorization: Bearer $CURATOR_TOKEN"
curl -s -X DELETE http://127.0.0.1:11436/api/reminders/rem_abc123 \
  -H "Authorization: Bearer $CURATOR_TOKEN"

# Subscribe the main session to job events (job_id omitted = all jobs)
curl -s -X POST http://127.0.0.1:11436/api/subscriptions \
  -H "Authorization: Bearer $CURATOR_TOKEN" -H "Content-Type: application/json" \
  -d '{"harness": "opencode", "session_id": "ses_main", "label": "main session",
       "digest_interval_s": 600}'
curl -s "http://127.0.0.1:11436/api/subscriptions?status=active" \
  -H "Authorization: Bearer $CURATOR_TOKEN"
curl -s -X DELETE http://127.0.0.1:11436/api/subscriptions/sub_abc123 \
  -H "Authorization: Bearer $CURATOR_TOKEN"
```

`PATCH /api/subscriptions/{id}` pauses or resumes; `DELETE` cancels
idempotently. `POST /api/jobs/{job_id}/reminders` is the job-scoped shortcut
(404 when the job is missing). Validation is strict: unknown fields, unknown
harnesses, unknown event names, bad timestamps, out-of-range repeats, and
oversized text or metadata are all 422s. Reminder text is bounded to 4000
characters and metadata to 8192 bytes; timestamps are normalized to the
store's canonical UTC form.

`cwd` is optional on the reminder and subscription routes: it is
informational metadata only, never a creation gate, and OpenCode delivery
resolves a stable existing runtime directory at send time (section 16.2). A
stale, moved, or nonexistent `cwd` is accepted as-is.

A small CLI covers the same store directly:
`python -m curator reminders list|create|cancel|subscriptions`.

### 16.7 Security notes

* All notification routes require the curator bearer token; no route is open
  except `/health`, which exposes no notification data.
* Notification text and metadata are bounded and sanitized by convention:
  the notifier includes only job ids, event types, states, and short details;
  tokens, logs, and secrets never enter a reminder.
* Curator workers never write directly to another session's files: delivery
  goes through the harness adapter (OpenCode synthetic API) or, for PI, the
  queued outbox only.

### 16.8 Tests

`tests/test_curator_notifier.py` covers the migration chain through 010
(fresh, version-8, and version-9 upgraded databases), the reminder and
subscription stores (bounds, idempotency, atomic claims, recurrence, backoff,
stale-claim recovery), the OpenCode adapter (legacy argv, compact `--data`,
URL encoding, `follow_up` mapping, session-keyed cwd resolution with stale,
missing, and deleted-or-moved directories, and the session-unavailable
error), the scheduler (single delivery, PI queued
without any subprocess, thread lifecycle), and the outbox (noise skipping,
event filters, job scoping, digest coalescing and flushing, replay dedup).
The fixup regression tests cover: new subscriptions not replaying historical
events (high-water cursor), the default event set skipping non-default and
unknown events, explicit event lists overriding the default, noise staying
suppressed when explicitly listed, digest truncation preserving the newest
line (with the ellipsis case), stale `delivering` claims being recovered or
failed instead of sticking, fresh claims never being stolen, and progress
digests not duplicating lines after a cursor rewind.
`tests/test_curator_notifications_api.py` covers the HTTP surface:
401 on every new route without a token, CRUD, 404/422 validation,
idempotent duplicate POSTs, reminder and subscription creation without a
`cwd` (and acceptance of a stale `cwd` as informational metadata), OpenCode
and PI acceptance through the injected hooks, and the untouched existing
endpoints.

## 17. Curator page session chat (backend)

The Curator page can chat with the sessions the curator already manages. This
slice is backend-only: four authenticated routes under `/api/chat` in
`curator/server.py`, backed by `curator/chat.py`. The page never holds
`CURATOR_TOKEN`, never talks to OpenCode or PI itself, and never supplies a
working directory: it lists, reads, and sends through the curator, which
resolves everything from its own state and reuses the section 16 reminder
thread for delivery (no parallel notification stack).

### 17.1 What counts as a chat session

A session is chat-capable when it exists in curator state, from either source:

* **Job sessions**: rows in `sessions` joined to their `attempts` and `jobs`
  (interrupt-only rows with no attempt are excluded), not deleted.
* **Operator subscriptions**: rows in `job_subscriptions` with `status='active'`.

`GET /api/chat/sessions` merges both sources into one entry per
`(harness, session_id)` with `sources: ["job"]`, `["subscription"]`, or both,
plus the job id/state/kind, the subscription label, the recorded working
directory, and `can_chat` (whether a harness client is registered for that
harness in this service).

### 17.2 HTTP API

Every route is bearer-protected like the rest of the service
(`CURATOR_TOKEN`); none is unauthenticated.

```bash
# Chat-capable sessions (jobs + active subscriptions)
curl -s http://127.0.0.1:11436/api/chat/sessions \
  -H "Authorization: Bearer $CURATOR_TOKEN"

# Redacted recent history for one session (limit 1..200, default 40)
curl -s "http://127.0.0.1:11436/api/chat/sessions/ses_main/messages?limit=20" \
  -H "Authorization: Bearer $CURATOR_TOKEN"

# Send a chat message (201; 200 when the idempotency_key already exists)
curl -s -X POST http://127.0.0.1:11436/api/chat/sessions/ses_main/messages \
  -H "Authorization: Bearer $CURATOR_TOKEN" -H "Content-Type: application/json" \
  -d '{"text": "what is the status?", "delivery": "queue",
       "idempotency_key": "chat-1"}'

# Job events for a session bound to a job (heartbeat-free, after-cursor paging)
curl -s "http://127.0.0.1:11436/api/chat/sessions/ses_main/events?after=0&limit=50" \
  -H "Authorization: Bearer $CURATOR_TOKEN"
```

`POST` body fields (anything else is 422): `text` (required, 1..4000
characters), `delivery` (`steer`, `queue`, or `follow_up`; default `queue`),
`resume` (boolean, default true), `description` (default "Curator chat
message", bounded to 200 characters), `idempotency_key` (bounded to 200
characters), `created_by`/`requested_by` (default `chat`), and `harness`
(only to disambiguate a session id that matches several harnesses; it is a
selector, never a reminder field).

Sending creates a durable reminder due now (`source=api`,
`metadata={"channel": "chat", "origin": "http"}`) and returns the reminder
row, the resolved session (`harness`, `session_id`, `cwd`, `job_id`), and the
delivery mode. The existing notifier thread delivers it on its next tick
through the section 16 primitives, with the same retry, backoff, attempt
budget, and idempotent delivery semantics. A `GET` of the same
`idempotency_key` returns the existing reminder instead of duplicating it.

`GET .../events` reuses `store.event_window` on the session's bound job with
`hide_heartbeats=true` and the same `after`/`limit` paging as the job events
route. A session without a job (a pure operator session) answers with an
empty window and a `note`; such sessions receive job notifications through
their subscription, not through this endpoint.

### 17.3 Scoping, redaction, and limits

* **Only known sessions resolve.** The path `session_id` must match curator
  state (17.1). A malformed id (anything outside `[A-Za-z0-9_.:-]`, longer
  than 128 characters, or not starting alphanumeric) is 422; an unknown id is
  404; an id matching several harnesses or several working directories is 409
  unless `harness=` names one. No route accepts a command, a cwd, or a target
  path from the caller: the delivery directory is the recorded session
  directory, else the subscription cwd, else the job worktree.
* **History is sanitized before it leaves.** Text parts are redacted with the
  API layer's secret patterns (`curator/api.py` bearer/key rules) and
  truncated to 4000 characters; tool parts are reduced to tool name and
  status (inputs and outputs never leave); reasoning and other part types are
  dropped. History is read through the harness client (`recent_messages`),
  never by touching session files.
* **Graceful unavailability.** A harness that cannot be reached answers 502
  on history reads (the client's own empty-list degradation still applies);
  an unregistered harness answers 503. Sending never fails on harness
  availability: the reminder is durable and the notifier retries it.
* **Rate limiting.** Sends are capped per session at 10 messages per 60
  seconds (in-process sliding window; a restart clears it, which only relaxes
  the bound briefly). A rejected send is 429 with a retry hint and is never
  persisted.
* **PI sessions** are listed from session files. When a live PI RPC session is
  registered, chat/reminder delivery is injected over RPC (steer/follow_up).
  When no live PI RPC transport exists for the target session, the message is
  accepted and parked by the notifier as `queued` (section 16.3).

### 17.4 Tests

`tests/test_curator_chat_api.py` covers the HTTP surface with the fake
harness and synthetic sessions only: 401 on every route without a token,
merged listing (job + subscription sources, cancelled/deleted rows excluded,
`can_chat` for unregistered harnesses), history reads through the harness
with redaction, tool-part reduction, reasoning drop, and truncation, 404/422/409
session resolution including the harness filter and multi-cwd ambiguity,
send-to-reminder with notifier delivery (metadata `channel: chat` survives),
subscription-cwd resolution, idempotent duplicate sends, field validation
(including rejection of a caller-supplied `cwd`), rate limiting, PI queued
without delivery, and the events endpoint (heartbeat-free paging, unbound
session note). Unit tests cover the rate limiter window and the sanitizer
bounds.

<!-- CONTINUE -->

## 18. Vision helper for UI jobs

### 18.1 Purpose

UI jobs often need to inspect screenshots to diagnose layout issues, overlapping
elements, cut-off text, and other visual defects. Most free models that run
Curator jobs cannot see images, so UI jobs work blind. The local vision model
(`VISION_LLAMA_SERVER_URL`, OpenAI-compatible, already used by
`curator/catalog.py`) is allowed for QUICK questions like this.

### 18.2 CLI: ``python -m curator look``

```
python -m curator look IMAGE [IMAGE2] "question"
```

- Prints a plain-text answer, usable from a job's shell inside its worktree.
- Default question for one image: *describe the screen; list overlapping,
  cut-off, unreadable or off-screen elements, wrong alignment and very small
  controls, each with its position*.
- Two images: *compare them*.
- Images: png, jpg, webp; must resolve (after symlinks) inside the job's
  worktree; the job artifact directory for a worktree job is
  `<worktree>/.curator-reports`, which lives inside the worktree. Anything
  outside the worktree is refused. Paths: explicit `--worktree`, else
  `CURATOR_WORKTREE`, else the current directory.
- File size limit: 5 MB. Large images are scaled down to max 1536 px on the
  longer side (requires Pillow; without it the size limit is enforced but no
  scaling occurs).
- Never starves other work: one question at a time across all jobs (a file
  lock with a 30 s wait limit), 90 s total timeout, short `max_tokens` (512).
  Health check: 5 s. If the lock is busy the command waits, then exits 3
  with "Another vision query is in progress (lock timeout)".
- Does NOT take the `local:single-gpu` job slot, and never loads, swaps or
  restarts a model. If the vision server is not healthy, prints
  "vision model not available" and exits 3.
- The image goes only to the local server, never to a remote provider; no
  image content is logged.
- Logs one line per call: `ok`, `busy`, `unavailable`, `failed`, with duration.

### 18.3 UI job brief instructions

Where the curator adds its own instructions to a brief, two short lines are
added, only for UI jobs (kind `frontend_ui`, or the brief mentions a whole
word `screenshot`, `layout`, `ui` or `frontend`):

1. How to call it:
   `python -m curator look IMAGE.png "your question"` (or two images to compare).
2. That its answer is a hint to verify with DOM measurements, not proof.
   Also notes that a headless Chromium is available through
   `PLAYWRIGHT_BROWSERS_PATH`.

### 18.4 Logging

Each call logs a structured line:
```
look call: status=ok duration=1.23s images=1 worktree=/path/to/worktree
```
Status values: `ok` (answer printed), `busy` (lock wait exceeded, exit 3),
`unavailable` (vision server not healthy, exit 3), `failed` (any other error,
exit 3). An error message goes to stderr; the answer goes to stdout.

## 19. Stuck-job and verification-loop guards

Two guards stop the supervisor from burning time on a job that cannot make
progress.

### 19.1 Verification-failure circuit breaker

When an attempt commits work but post-commit verification fails, the supervisor
already gives the same session a bounded in-session fix-up (existing behavior).
If the failure still remains and the attempt falls through to another route, the
supervisor now counts post-commit verification failures per commit. After
`CURATOR_MAX_VERIFICATION_FAILURES` failures for the same commit (default 5,
minimum 1), it stops rerouting to more models, marks the job `needs_human`, and
emits durable `VERIFICATION_FAILED` and `VERIFICATION_CIRCUIT_BREAKER` events
with the verification reasons, commit, count, and limit. `ROUTE_FALLTHROUGH`
events also carry the verification reason(s) and detail so the reason is visible
in logs and the event stream, not only the classification.

This prevents the "committed once, then rotated forever" loop while preserving
normal successful jobs and the existing in-session verify-fixup path.

### 19.2 Stuck-job watchdog

The server runs a periodic watchdog loop (`CURATOR_WATCHDOG_S`, default 60
seconds; 0 disables). Each tick inspects running and queued jobs and escalates
jobs that show:

- no meaningful progress for `CURATOR_JOB_NO_PROGRESS_S` seconds (default 1800)
- running with no commit for `CURATOR_JOB_MAX_RUNTIME_S` seconds (default 3600)
- excessive attempts (`CURATOR_JOB_MAX_ATTEMPTS_TOTAL`, default 30)
- many models that worked on it and did not finish (`CURATOR_JOB_MAX_FALLTHROUGHS`, default 20). A model that
  refused before doing any work (full, out of quota, not free, session too long) does not count
- repeated identical verification failures (uses `CURATOR_MAX_VERIFICATION_FAILURES`)
- capacity requeue loops (`CURATOR_JOB_MAX_REQUEUE_LOOPS`, default 10), counting only runs in
  which a model did work

A queued job is never stopped for waiting, however long no free model has room. If the dispatcher no longer
holds a queued job after `CURATOR_JOB_STUCK_QUEUED_S` seconds (default 1800), the job is put back in front of
it (`JOB_REQUEUE_KICKED`).

A stopped job shows `continues_at` and `recovery_try` while it goes on by itself. `asks_person` is true only when no
automatic try is left or possible; only then is it listed in `/api/reviews` and sent as a notification.

Separately, one attempt stops after 30 minutes (`CURATOR_MAX_RUNTIME_S`). While it still changes files or
commits, it gets up to three times that.

- **Frozen after first token**: if a step has produced a first token, no tool is running, and nothing was streamed for 60 seconds (`POST_FIRST_TOKEN_STALL_S`), the supervisor interrupts it, counts it as slow for that model (`SLOW_ROUTE`, reason `frozen_after_first_token`), and goes on with the next model in the same session. A running tool (a long test) is not touched, and the wait for a first word keeps its own rule. A step whose newest message is already complete is not treated as frozen. One frozen answer does not cool the model for 900 seconds; repeated slowness is what puts a model behind the quick ones.

On escalation the watchdog emits a durable `JOB_WATCHDOG` warning event with the
reason(s) and counters, then marks the job `needs_human` with a `JOB_NEEDS_HUMAN`
event (only when the job is still in the observed running/queued state, so a
just-completed job is never overwritten). A running supervisor observes the
`needs_human` state and stops the attempt cleanly; if no live worker/lease
remains, the watchdog closes orphaned attempts and releases leases.

### 19.3 PI session tracking

PI session records are normalized with stable id, directory, and updated/created
timestamps (falling back to file mtime when needed) so session resolution and the
writer check see the same session identity. The supervisor resolves and records a
session id before/after process exit so PI attempts do not end with
`session_id = None`, and `verify_no_writer` excludes the current attempt's own
recorded session ids. OpenCode session behavior is unchanged.

## 20. Job recovery

- **Busy is not failed.** A job ends as `failed` only when every eligible route was tried and failed. If any
  route was at capacity or cooling down, the job goes back to `queued` (`CAPACITY_REQUEUE`). After a run that
  tried a route it waits 60 s, doubled each time, at most 15 minutes. When nothing could be tried it looks again
  as soon as the first route is back, at most 2 minutes later, and such waits never count toward the watchdog's
  requeue limit.
- **Cooldowns** last until the reset the provider states, and never longer than 15 minutes, whatever the reason:
  after that the model is asked again, just in case. A job does not wait for one, it goes on to the next model.
  A model that refused is asked one short question every 15 minutes until it answers, also after its cooldown.
  They cover only the model that refused: its neighbours on the same service are asked themselves. Only a
  rejected key closes the whole account. `freepi`, `duckai` and `ollama-cloud` are separate
  accounts even though OpenCode reaches them.
  They are asked through the program: OpenCode's own address only knows them as paid models.
- **A provider that keeps refusing** ends the run after its third refusal in a row (a few seconds), for workers and
  reviewers alike. OpenCode itself would ask eleven times, two minutes and more, and has no setting for that.
  The next model takes the session over.
- **The watchdog's runtime limit** counts from the start of the current run, not from submission.
- **Task files** retry an item whose job failed or needed a human, up to `CURATOR_TASK_FILE_MAX_RETRIES` times
  (default 2). The retry keeps the worktree and is told why the last run stopped. After that the item is
  `failed` with `last_reason`. Cancelled jobs are not retried. An item is `in_review` until its job is `done`.
- **A rejected review** moves the job to `rejected` at the next `reconcile-pushed`, not to `done`. Its task-file
  item is retried with the review note in the brief. When you send the fix as a job of your own instead, link
  that job to the item first.
- `PATCH /api/task-files/{id}/items/{item_id}` with `status` and/or `job_id` corrects an item after work was
  integrated by hand. Such an item is not changed again by the feeder.
- **Landing** (`curator/landing.py`): approved work merges itself. `CURATOR_LANDING="owner/name:base, ..."` in `.env`
  switches it on per repository; empty means a person merges. It uses the SSH key Curator already pushes with, no token.
  The reviewed commit is merged with the newest base in a folder of its own, pushed to `land/<job id>`, and CI checks
  that exact commit. Green: it is pushed to the base, never by force. The base moved meanwhile: merged and checked again.
  Red: one more run, then the same job gets the failing checks back. A conflict goes back to the same job too.
  Sent back and finished again without a new commit counts as not done: it goes back with the same points, and after
  the third time a person looks at it.
  A person can take an approval back until the work is on the base branch: "Send back to AI" and "Disapprove" stay on the
  review page of a finished job that is still on its way, and the verdict API accepts them (409 once it is merged).
  Changes to `.github/workflows` always wait for a person. One job at a time per repository. Work approved before landing
  was switched on is left alone, and so is work a person finished (`accepted_with_fixes`). Deploying is not part of it.
- **AI review** runs once per finished job, skips reviewers that are cooling down, and records
  `AI_REVIEW_EXHAUSTED` when no reviewer gave a usable verdict. It runs in a temporary detached
  checkout of the job's commit, never inside the job's own worktree, so a review is not a writer
  and cannot change the job's files; a new job for the same worktree starts normally while a review
  is in progress. The review is skipped (with `AI_REVIEW_SKIPPED`) when a newer job took over the
  worktree, when a person already reviewed the job, or when the job failed before any attempt.
  An OSError at launch such as `Argument list too long` (a prompt over the CLI's 128 KiB argument
  limit) is recorded as `AI_REVIEW_PROMPT_TOO_LARGE`: it is a Curator fault, so no other model is
  tried with the same prompt and no route is cooled for it.
- **reconcile-pushed** marks an `awaiting_review` job `committed_and_pushed` and `done` only when a
  fresh `git fetch origin` shows the job's own commit (or a commit with the same stable patch id)
  contained in `origin/main` or `origin/microservices`. A match on any other remote branch, on a
  local branch, or on the commit subject alone is not proof: the job stays `awaiting_review`.
- **Provider recovery.** A model whose probe failed for a passing reason (quota, capacity, throttle, credit,
  transport) is excluded from every job, so it is looked at again every 15 minutes, or every 5 while a job is
  queued, instead of at the 6-hour idle cadence. Each pass probes two models per account: the strongest and the
  one checked longest ago. When one answers, its blocked siblings are probed at once, old cooldowns are cleared
  and waiting jobs may use the account immediately. A provider's stated reset is respected; OpenRouter's
  `free-models-per-day` limit resets at UTC midnight. Probes run on their own thread and never block the API,
  take a job slot, or use the local GPU.

## 21. Maintenance: stop cleanly, go on afterwards

Use this before you turn the machine off or update Curator.

- `POST /api/maintenance/drain` (or `python -m curator maintenance drain`) with
  `minutes` (1 to 1440, default 10), `reason` and `after_restart`. From that
  moment no new job, AI review or probe starts. New submissions are accepted and
  wait. Running jobs may finish until the time is up; then each one is stopped,
  its work is saved in a commit on its branch, and it goes back to the queue.
- `GET /api/maintenance` (or `maintenance status`) says how far it is.
- `POST /api/maintenance/cancel` (or `maintenance cancel`) ends it. Jobs it had
  already stopped are queued again.
- `after_restart: resume` clears maintenance at the next start. `stay` keeps it
  on through restarts until somebody cancels it.

A plain stop of the service does the same in short: every running job is stopped,
its work is committed, and it goes on at the next start.
`CURATOR_DRAIN_TIMEOUT_S` (default 30) limits how long that may take, and must stay
below the container's `stop_grace_period`.

At a start, jobs that maintenance stopped go first, in the order they were
created, before every job that was still waiting. After a power cut or a kill,
interrupted jobs are queued again too. A job that finished before it could be
stopped stays finished, and one job that cannot be read is marked failed without
keeping the service from starting.

Cancelled work whose folder is never merged is put away rather than left on disk
for ever: when every job of a folder is `cancelled` and the newest ended more than
`CURATOR_CANCELLED_WORKTREE_GRACE_S` seconds ago (default three days), the
cleanup commits what is uncommitted, points `refs/keep/<folder name>` at the last
commit, reads the ref back and compares it, and only then removes the folder and
its branch. A `WORKTREE_PUT_AWAY` event on each job records the ref, so the work
can be recovered with `git worktree add <folder> refs/keep/<name>`.

## 22. One session per job, whatever model works in it

A job keeps its session for its whole life. When a model runs out of free quota,
turns paid, stops answering, fails its checks or loses its connection, the next
model goes on in the same session, on OpenCode and on PI. The same holds after a
stall, after waiting in the queue, after a restart, and for a sent-back or
follow-up job in the same worktree. The AI reviewer keeps its own session.

**The session has no size limit.** Models that hold the whole session are tried
first. When only a smaller model is free, it works in a compacted copy, made by a
model that can read all of it. The full session is never shortened, and the small
model can read it as a file.

**A new session** is started only when the old one no longer exists, two providers
refused its content, three different models in a row could not work in it, or no
model could make a copy small enough. A worker that has earlier sessions behind it
finds them as text files in `.curator-reports/sessions/` (never committed, secrets
removed), with an `INDEX.md`, and every prompt it gets reminds it to look there.

Sessions of open jobs, and the newest one of each worktree, are kept by the
cleanup sweep however long they are idle. The events `SESSION_CARRIED`,
`SESSION_COMPACTED` and `SESSION_NEW` (with the reason) show what happened, and
`GET /api/jobs/{id}` has `sessions_used`.

## 23. Cost tracking

The curator records token usage and commercial-equivalent costs for every attempt. Because a single session can span multiple attempts with cumulative token counts, the true per-attempt cost is computed by taking the incremental tokens for each attempt (current cumulative minus highest previous cumulative, floored at zero; if tokens drop the session was reset and the full value is counted). Each incremental token chunk is priced at the model that ran that attempt.

### 23.1 API

- `GET /api/costs` - Aggregate cost data with query parameters:
  - `group`: `day`, `week`, `month`, `model`, `provider`, `project`, `job`, `kind`, or none (overall only)
  - `from`: start date (YYYY-MM-DD, inclusive)
  - `to`: end date (YYYY-MM-DD, inclusive)
  - `model`: filter by model native_id
  - `provider`: filter by provider_id
  - `project`: filter by worktree repository name (basename)
  - Returns `overall` (paid, would_have_cost, saved, tokens by type, attempts, jobs), `rows` (per group), `series` (daily tokens split by top 6 models + Other), and `coverage` (recorded_since, attempts_without_tokens, attempts_without_price).

- `GET /api/costs.csv` - Same data as CSV for spreadsheet import. Cells starting with `=`, `+`, `-`, `@` are escaped with a leading apostrophe to prevent formula injection.

Both endpoints require the normal token check when `CURATOR_TOKEN` is set. Weeks start on Monday; days and weeks follow the service's configured time zone (not UTC).

### 23.2 Dashboard

The Curator tab includes a "Costs" subtab showing:

- **Overall KPIs**: Paid (real spend), Would Have Cost (commercial equivalent), Saved (difference), Tokens, Attempts, Jobs.
- **Saved in all header**: The "Saved in all" amount at the top of the Curator page is the overall total across all recorded jobs since recording began (the same totals as `GET /api/costs`), not a sum over the currently shown job list. The server keeps this total for 60 seconds and renews it in the background, so no page view waits for the full costs scan. The amount is the same regardless of the jobs list limit and does not fall when new jobs arrive or old jobs leave the list.
- **Period selector**: Today, 7 days, 30 days, All time, Custom dates (kept in URL for deep linking).
- **Breakdown selector**: Day, Week, Month, Model, Provider, Project, Job, Kind (sorted by date for time groupings, by cost for others).
- **Stacked bar chart**: Daily/weekly tokens split by model (top 6 models with fixed colours, rest as "Other"), with legend, hover values, and keyboard-focusable tooltips.
- **Table**: Per-group rows with name, would-have cost, paid, tokens, jobs, and share bar. Clickable rows drill down (e.g., a model shows its days and jobs).
- **Filter chip**: Visible when drilled, click to clear.
- **Coverage notice**: Plain statement of missing data (e.g., "Recorded since 21 Dec. 41 attempts have no price.").
- **CSV export**: One-click download.
- **Responsive**: Mobile (390px) uses 2-column KPI grid, card-style tables, no horizontal scroll. Tablet (820px) and desktop (1440px) use full width.
- **Accessibility**: Screen-reader table with same data, 44px touch targets, tabular figures for numbers.

### 23.3 Data integrity

- Token totals use integer micro-USD; rounding only for display.
- Sum over every breakdown equals the overall total exactly.
- `cost_microusd` is 0 for free routes (actual spend); `would_have_cost_microusd` is the commercial equivalent.
- For paid routes, `cost_microusd` records actual spend from provider billing; the schema supports this but current routes are all free.
- Coverage fields (`recorded_since`, `attempts_without_tokens`, `attempts_without_price`) never show missing data as $0.

## Limits a model waits on, and stuck reviewers

OpenCode keeps a provider refusal (for example "20 requests per day, retry in 8h21m") on the message and
waits by itself. After one quiet minute the supervisor reads it, ends the attempt, records the limit with the
time the provider gave (`PROVIDER_LIMIT_SEEN`) and lets the next model go on in the same session. A wait that
ends within a minute is left alone. An offer to upgrade behind a timed free limit does not make a model paid.

A reviewer gets three times what it usually needs, from its own finished reviews (5 to 15 minutes; 15 until five
reviews are known). One that failed at least four times in a day, and more often than it answered, is asked last.

## Studios for jobs

A job whose task mentions pictures, sound, music, podcasts, animations or text in pictures is told about
`curator/curator-studio.sh`:

```text
picture PROMPT out.png [--size 1216x832]
edit photo.png PROMPT out.png [--with second.png]
speak TEXT out.wav [--voice af_heart]        (TEXT can be @file)
music PROMPT out.wav [--seconds 20]
song STYLE out.wav [--lyrics @words.txt] [--seconds 120]
sheets song.wav FOLDER [--lyrics @words.txt]   (chords, tune and words as sheet music)
talk @script.txt out.wav --voice Ann="a warm woman" --voice Ben="an old man"
podcast TOPIC-or-@script out.wav [--words 400]
animate a.png [b.png ...] out.webp
read document.pdf
describe picture.png
```

It uses the same routes as the dashboard (`ALPACA_WEB_URL`, default `http://alpaca-web:5000`), reads and writes
only inside the job's folder, and asks for everything as background work: people and the voice assistant go
first.

## 23.5 Looking back on merged work

When no job waits or runs, Curator reads its merged work once more, the newest first (`curator/look_back.py`).
A free online reviewer that neither wrote nor reviewed the change sees it beside the project as it is today and names
at most one fault, the worst. A second, different reviewer is asked whether exactly that happens. Only when it says so
does an ordinary job repair it, in a fresh folder, with a test that fails first, its own review and its own merge.
One such repair is open at a time.

It never holds up a job: it takes no coder's place, and a job that arrives in the meantime starts at once. Every
merged work is looked at once. At most `CURATOR_LOOK_BACKS_A_DAY` works are read in 24 hours (default 8, 0 turns it
off), because the reviewers share their free requests with the jobs. Private work is never sent anywhere.

The job overview shows it as `look_back`: `nothing found`, `named` (waits for the second opinion), `not confirmed`,
`confirmed` with the job that repairs it, or `not looked at` with the reason. The event is `LOOKED_BACK`.

## 24. Brief rules on this change

The Samsung TV app work (`scripts/build_tizen_app.py`, `scripts/app_icon.py`, `arcade/static/tv_stage.js`, `docs/family_games.md`) follows the standing brief rules:

- Nothing hardcoded about models or providers: the Tizen build resolves the games server address from the build-time argument or `TIZEN_SERVER_ADDR` (with `WEBOS_SERVER_ADDR` as a documented deliberate alias) and logs which source it used; it never invents a server address.
- Unknown numbers are reported as "unknown" and never 0: no TV model, firmware, or device metric is guessed; `docs/family_games.md` states plainly that the package has not been tried on a real Samsung TV yet.
- No new setting without a default: this change adds no model, provider, or dashboard setting; the build takes an explicit address and output folder instead of silently choosing one.
