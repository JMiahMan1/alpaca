# What's New

The optional **What's New** tab surfaces recent change at a glance in the Alpaca dashboard.

## Sections

1. **Latest benchmarks** - the newest run per suite, its top models, score and pass-rate deltas against the previous run.
2. **New models** - provider candidates that were not in the previous snapshot, plus local models newly pulled (first seen via the model tracker).
3. **Hardware-fitting HF picks** - top Hugging Face GGUF repos by downloads/likes that plausibly fit local GPU or RAM, with `pull_model` hints.

## Configuration

| Env var | Default | Purpose |
|---|---|---|
| `ALPACA_WHATS_NEW_ENABLED` | `1` | Kill switch. `0` (or `false`/`no`/`off`) skips blueprint registration, hides the nav tab, and skips frontend fetch. |
| `ALPACA_WHATS_NEW_CACHE_DIR` | `data/whats_new` | Where the cached snapshot JSON is written. |
| `ALPACA_WHATS_NEW_VRAM_GB` | `24` | Override GPU VRAM budget for the HF fit check. |
| `ALPACA_WHATS_NEW_RAM_GB` | `32` | Override system RAM budget for the HF fit check. |

## Data flow

- `GET /api/whats-new` reads the cached snapshot (`data/whats_new/cache.json`) and kicks off a background refresh when the cache is missing or older than six hours.
- `POST /api/whats-new/refresh` starts a background refresh unless one is already running; returns `{"started": bool}`.
- All remote data is fetched in a background thread; network failures are recorded per source in the snapshot `errors` map and rendered as a small "unavailable" note. They never raise.

## Removing the plugin

Delete `web/whats_new.py`, `web/static/js/whats_new.js`, `tests/test_whats_new.py`, and the `{% if whats_new_enabled %}` hook lines in `web/app.py` and `web/templates/index.html`. The rest of the dashboard is unaffected.
