# Curator: allow explicitly allowlisted private OpenCode providers

## Objective

Let Curator discover a small, explicitly configured allowlist of OpenCode providers whose base URL is loopback/private/LAN (for example a local OpenAI-compatible bridge to an external service), while keeping the existing default protection that ignores LAN/private providers.

Immediate use case: `duckai` is a local guard proxy at `http://172.18.0.1:18081/v1` in front of a Duck.ai bridge; Curator currently skips it in `curator/catalog.py` because `_points_at_the_lan()` rejects private IPs. Freepi (public URL) is already discovered and probed successfully.

## Baseline / files

- Alpaca `main` (includes the session-notifications feature and migration `_migration_010`).
- `curator/catalog.py`: `discover_opencode`, `_route_from_opencode_entry`, `_points_at_the_lan`, `OPENCODE_SKIP_PROVIDERS` / skip-provider env handling.
- `docker-compose.yml` curator env mapping, `curator/server.py` if any startup/env plumbing is needed.
- `docs/MODEL_CURATOR.md`, tests such as `tests/test_curator_catalog.py`, `tests/test_curator_harness_option.py`, or new focused test file.

## Required behavior

1. Add an environment variable `CURATOR_OPENCODE_ALLOW_PRIVATE_PROVIDERS`:
   - Comma-separated list of OpenCode provider IDs (trimmed, case-insensitive, empty entries ignored); default empty = current behavior unchanged.
   - Read at discovery time (helper function) so tests can monkeypatch `os.environ` without restarting module state.
   - In `discover_opencode` / `_route_from_opencode_entry`: if `_points_at_the_lan(settings.get("baseURL"))` is true, skip the entry **unless** its provider ID is in the allowlist.
   - Provider IDs in `CURATOR_OPENCODE_SKIP_PROVIDERS` must still be skipped even if also allowlisted (skip wins).
   - Only the explicitly allowlisted provider gets through; no broad bypass for other private/LAN providers, loopback providers, `.local`/`.lan`/`.internal`, or `host.docker.internal`.
   - Preserve existing route semantics for allowed entries: route `native_id` is `<provider_id>/<model_id>` (e.g. `duckai/gpt-6-luna`), provider_id stays as existing OpenCode adapter/provider convention, free detection and cost checks unchanged, tool support from model capabilities unchanged, privacy classification stays **hosted** (not local) so privacy/private jobs remain protected and only dev/hosted policy jobs can select it.
   - Do not print or log provider baseURL secrets; normal debug/route logging must remain redacted as before.
2. Wire env passthrough/documentation:
   - Update `docker-compose.yml` curator service env (alongside `CURATOR_OPENCODE_SKIP_PROVIDERS`) with `${CURATOR_OPENCODE_ALLOW_PRIVATE_PROVIDERS:-}`.
   - Document in `docs/MODEL_CURATOR.md`: env name, comma-separated provider IDs, default empty, security rationale (default blocks LAN/private OpenCode providers), example `CURATOR_OPENCODE_ALLOW_PRIVATE_PROVIDERS=duckai`, warning that an allowed local bridge may reach an external hosted service and must respect hosted/privacy policy.
3. Tests:
   - With env unset, a private/LAN provider entry (baseURL `http://172.18.0.1:18081/v1`) is excluded; a public provider (e.g. `https://inference.freepi.ai/v1`) is included.
   - With `CURATOR_OPENCODE_ALLOW_PRIVATE_PROVIDERS=duckai`, the `duckai` entry is included with expected native_id, free/tool/privacy values; non-allowlisted private provider remains excluded.
   - Whitespace/case/multiple entries work; skip-provider takes precedence; loopback/localhost and `.local` hostnames still blocked unless allowlisted.
   - Existing `discover_opencode`/catalog tests unchanged and passing.
4. Verification: run relevant pytest suite (`tests/test_curator_catalog.py`, notifications/catalog tests as appropriate), `ruff check curator/ tests/` if configured, and `bash scripts/check_no_dashes.sh`. Commit locally and write the standard Curator JSON report; do not push.

## Acceptance

- `CURATOR_OPENCODE_ALLOW_PRIVATE_PROVIDERS=duckai` lets Curator discover `duckai/gpt-6-luna` from the local guard bridge without weakening default rejection of private/LAN OpenCode providers.
- Docs and compose env updated; tests cover default exclusion, allowlist inclusion, skip precedence, and privacy class hosted.
