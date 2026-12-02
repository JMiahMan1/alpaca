# What's New

The optional **What's New** tab surfaces recent change at a glance in the Alpaca dashboard.

## Sections

1. **Latest benchmarks** - the newest complete run per suite (general, SharedLLM, multistep), its top three models ranked with the same leaderboard row formulas the dashboard uses, derived pass rate, tok/s when available, and the score delta against the same model's previous complete run in that suite. Quick, partial, and test runs are excluded; a suite with no complete runs shows a readable reason instead of blank scores.
2. **New models** - provider candidates that were not in the persisted `seen` map, plus local models newly pulled (first seen via the model tracker). On the first refresh every provider model is recorded with `baseline: true` and only local pulls are listed, with a "Watching N provider models" note; afterwards genuinely new ids appear.
3. **Hardware-fitting HF picks** - top Hugging Face GGUF repos by downloads/likes created in the last 60 days, filtered to text-generation/vision-language repos. File size comes from the repo blob listing (preferred `Q4_K_M` sibling), falling back to a parameter-count estimate; picks are classified `fits_gpu` (<= 0.85 of VRAM) or `fits_cpu_offload` (<= 0.7 of VRAM + RAM) and each carries a Pull button that POSTs to `/api/models/pull` exactly like the dashboard's HF browser.

## Configuration

| Env var | Default | Purpose |
|---|---|---|
| `ALPACA_WHATS_NEW_ENABLED` | `1` | Kill switch. `0` (or `false`/`no`/`off`) skips blueprint registration, hides the nav tab, and skips frontend fetch. |
| `ALPACA_WHATS_NEW_CACHE_DIR` | `data/whats_new` | Where the cached snapshot JSON (including the provider `seen` map) is written. |
| `ALPACA_WHATS_NEW_VRAM_GB` | proxy probe, else `8` | Override GPU VRAM budget for the HF fit check. The proxy `/admin/system` GPU total is used when unset. |
| `ALPACA_WHATS_NEW_RAM_GB` | proxy probe, `/proc/meminfo`, else `32` | Override system RAM budget for the HF fit check. |

## Data flow

- `GET /api/whats-new` reads the cached snapshot (`data/whats_new/cache.json`) and kicks off a background refresh when the cache is missing or older than six hours.
- `POST /api/whats-new/refresh` starts a background refresh unless one is already running; returns `{"started": bool}`.
- All remote data is fetched in a background thread; network failures are recorded per source in the snapshot `errors` map and rendered as a small "unavailable" note. They never raise.

## Removing the plugin

Delete `web/whats_new.py`, `web/static/js/whats_new.js`, `tests/test_whats_new.py`, and the `{% if whats_new_enabled %}` hook lines in `web/app.py` and `web/templates/index.html`. The rest of the dashboard is unaffected.
