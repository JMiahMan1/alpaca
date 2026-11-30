# AGENTS.md - Alpaca LLM Benchmark Suite

## Project Overview
Alpaca is an LLM model management, benchmarking, and telemetry dashboard for local GPU deployments. It provides:
- **Model pull/download** from Ollama Registry and Hugging Face GGUF repos
- **Router-based model management** with automatic hot-swap between models
- **Functional & performance benchmarking** across 307 general tests, 49 SharedLLM tasks and one
  multi-turn agentic workflow
- **Real-time telemetry** (VRAM, RAM, context usage) with self-healing triggers
- **Image generation** (stable-diffusion.cpp) with deterministic text composition
- **Audio**: Kokoro TTS, OpenVoice V2 voice cloning, speaker identification, and a procedural
  podcast mixer
- **Web dashboard** with SocketIO for live status updates, an arcade, and a sandbox

## Architecture & Services (Docker Compose)
The project's main Docker services, defined in `docker-compose.yml`:

| Service | Image | Role | Network | Port |
|---------|-------|------|---------|------|
| `llama-server` | `Dockerfile.llama-server` (llama.cpp CUDA) | Direct GPU inference server | Compose network | 8080 |
| `llama-server-prism` | `Dockerfile.llama-server-prism` (Prism ML llama.cpp CUDA) | Additive GPU inference server for models marked `engine = prism` | Compose network | 8082 internally, `127.0.0.1:8083` on host |
| `llama-server-vision` | `Dockerfile.llama-server` (same llama.cpp image as main) | Additive inference server for models marked `engine = vision`; GPU peer when free, CPU fallback when it is busy | Compose network | `127.0.0.1:8084` on host |
| `sd-server` | `Dockerfile.sd-server` (stable-diffusion.cpp CUDA) | Direct GPU image generation server | Compose network | 8081 |
| `audio-server` | `Dockerfile.audio` (pytorch CUDA) | TTS, music, voice cloning, speaker ID | Compose network | 8082 |
| `alpaca-proxy` | `Dockerfile.proxy` (FastAPI/Uvicorn) | Model router, proxy, slot management | **host** | 11434 |
| `alpaca-web` | `Dockerfile.web` (Flask/SocketIO) | Web dashboard, benchmark runner, podcast mixing | Compose network | 5000 |
| `alpaca-telemetry` | `Dockerfile.proxy` (async daemon) | Polls metrics, writes telemetry logs | Compose network | - |
| `alpaca-indexer` | `Dockerfile.proxy` (one-shot) | Model reindexing at startup | Compose network | - |
| `whisper` | `rhasspy/wyoming-whisper` (CPU) | Speech-to-text for Jarvis's voice (SharedLLM tries it before the server's own Whisper) | Compose network | 10300 |

**Which files need a rebuild, not a restart:** `web/`, `llm_benchmark_suite.py`, `online_providers.py`,
`analyzer.py`, `sandbox_exec.py`, `benchmark_tests.json`, `manuscript_rubric.py`, `alpaca-puller.py`
and `data/` are bind-mounted, so a change needs only `./scripts/restart-when-idle.sh`.
`alpaca-proxy.py`, `audio_server.py`, `tts_text.py`, `voice_clone.py` and `audio_loops.py` are COPYed into
their images and need `sudo docker compose up -d --build <service>` (`audio_loops.py` goes into both
`audio-server` and `alpaca-arcade`).

### Time zone
- Containers default to UTC and the code writes naive local timestamps (`time.strftime`), so a UTC
  container stamped results 7 hours ahead of the host and the dashboard showed them as the next day.
  Every service passes `TZ: ${TZ:-UTC}`; set `TZ=` in `.env` to the host's `timedatectl` zone
  (this box: `America/Phoenix`). A changed TZ needs the containers recreated (`docker compose up -d`),
  not restarted - and recreating `alpaca-web` kills a running benchmark, so wait until idle.

### Key Environment Variables
- `MODELS_DIR` - Path to Ollama models directory (`/models` in containers, `/usr/share/ollama/.ollama/models` on host)
- `ROUTER_MODELS_DIR` - Router symlink directory (`.alpaca-router` / `.alpaca-router`)
- `LLAMA_SERVER_URL` - URL to llama-server (usually `http://llama-server:8080` or `http://localhost:8080`)
- `PRISM_LLAMA_SERVER_URL` - URL to llama-server-prism (`http://llama-server-prism:8082` in compose, `http://localhost:8083` from the host-network proxy)
- `VISION_LLAMA_SERVER_URL` - URL to llama-server-vision (`http://llama-server-vision:8084` in compose, `http://localhost:8084` from the host-network proxy)
- `AUDIO_SERVER_URL` - URL to audio-server (`http://audio-server:8082` or `http://localhost:8082`)
- `LLAMA_DOCKER_CONTAINER` - Docker container name for llama-server (used by telemetry to query child process)
- `PRISM_ROUTER_MODELS_DIR` - Router symlink directory for Prism models (`.alpaca-router-prism` / `/router-models-prism`)
- `PRISM_LLAMA_DOCKER_CONTAINER` - Docker container name for llama-server-prism
- `VISION_ROUTER_MODELS_DIR` - Router symlink directory for vision models (`.alpaca-router-vision` / `/router-models-vision`)
- `VISION_LLAMA_DOCKER_CONTAINER` - Docker container name for llama-server-vision
- `VISION_GPU_MODE` - `auto` (default) uses the GPU when free with a CPU fallback, `cpu` hides CUDA entirely, `gpu` makes vision a normal GPU peer
- `VISION_CPU_BUSY_PERCENT` - Rolling CPU average above which `auto` keeps vision on the GPU if the GPU model is idle (default `75`)
- `VISION_CPU_BUSY_WINDOW_S` - Window for that rolling average (default `10`); no samples means not busy
- `VISION_THREADS` - CPU threads for llama-server-vision (default `6`)
- `VISION_SLOTS_CACHE_DIR` - Vision KV cache checkpoint directory (`.slots-cache-vision` / `/slots-cache-vision`)
- `TELEMETRY_DIR` - Output directory for `.jsonl` telemetry logs
- `SLOTS_CACHE_DIR` - KV cache checkpoint directory
- `PROXY_URL` - URL to alpaca-proxy (must be `http://host.docker.internal:11434` for `alpaca-telemetry` since proxy uses `network_mode: host`)
- `OLLAMA_REGISTRY` - Ollama registry URL (default: `https://registry.ollama.ai/v2`)
- `HUGGING_FACE_TOKEN` - Required for gated/private GGUF repos on Hugging Face
- `DOCKER_SOCK` - Docker socket path (`${DOCKER_SOCK:-/var/run/docker.sock}`), set this on colima

### Cross-Service Communication
- **llama-server** exposes REST API at `/props`, `/slots`, `/completion`, `/embeddings`, etc.
- **alpaca-proxy** sits in front of llama-server, provides `/api/tags`, `/api/chat`, `/admin/runtime`, `/admin/slots`, slot caching, model expiry. `POST /admin/restart` restarts llama-server (it cannot restart its own container, and answers that explicitly if asked).
- **audio-server** provides `/api/tts`, `/api/music`, `/api/voices*`, `POST /api/voices/identify` and `/calibrate`. It is the only service with torch, which is why speaker identification lives here and not in the dashboard.
- **alpaca-web** communicates with both proxy (model list, benchmark orchestration) and llama-server (telemetry history), and bridges `/api/audio/*` → audio-server plus the podcast mixer on top of it
- **alpaca-telemetry** polls proxy runtime + llama-server props/slots, writes per-model `.jsonl` files
- **llama-server-prism** exposes the same llama.cpp REST API on compose port 8082, published to the host only as `127.0.0.1:8083` (audio-server owns host 8082); it has its own router dir and models.ini.
- **llama-server-vision** exposes the same llama.cpp REST API on `127.0.0.1:8084`, has its own router dir/models.ini and slot cache, and reserves the GPU in compose. Its shell entrypoint exports `CUDA_VISIBLE_DEVICES=""` only when `VISION_GPU_MODE=cpu`; `auto`/`gpu` leave the device visible. It has no compose profile and no `depends_on`: an outage makes only vision models unavailable.
- **alpaca-proxy** routes only models explicitly marked `engine = prism` or `engine = vision` to those engines; every other model keeps using main `llama-server`. An unavailable Prism or vision server never takes main models down.
- Vision's GPU use is decided by `VISION_GPU_MODE`, not `ENGINE_VISION_USES_GPU` (removed). In `cpu` mode it stays isolated: vision loads never evict GPU engines and VRAM/step-down/swap-release/home-model rules ignore it. In `gpu` mode it is a normal GPU peer. In `auto` mode the proxy picks a hidden `@gpu` twin when the card is free (or when the CPU is busy and the resident GPU model is idle), and the public CPU section otherwise; a live GPU request is never interrupted or delayed.
- **Network topology**: `alpaca-proxy` is on `host` network; all other services use compose network. Telemetry needs `extra_hosts` + `PROXY_URL=http://host.docker.internal:11434` to reach proxy.


## Key Files & Responsibilities

### Core Python Files
| File | Role |
|------|------|
| `alpaca-puller.py` | CLI tool for pulling/downloading models from Ollama registry or Hugging Face; per-engine reindex and `migrate <model> --to <engine>` |
| `alpaca-proxy.py` | FastAPI proxy/router managing llama-server lifecycle, model switching, slot allocation, KV cache checkpoints; generic `ENGINE_TABLE` for main/prism/vision |
| `llm_benchmark_suite.py` | `LLMModelBenchmark` class - functional + performance benchmarks for llama.cpp models |
| `online_providers.py` | `OnlineModelProvider` adapter - queries OpenRouter, Hugging Face, Cloudflare Workers AI, OpenCode Zen, and the Claude/Codex/DeepSeek/Pi/Cline CLIs |
| `audio_server.py` | TTS (Kokoro) + music (MusicGen) + OpenVoice cloning + speaker identification, on :8082 |
| `voice_clone.py` | OpenVoice V2 tone-colour cloning, enrolment quality analysis, and cosine-based speaker ID |
| `tts_text.py` | Pure text normalisation for the TTS front end (scripture, dates, roman numerals, lexicon) |
| `multistep_benchmark.py` | The only genuinely multi-turn harness: 4 fixed turns + one healing pass |
| `context_awareness.py` | Resolves the live `n_ctx` and clamps `num_predict`; raises rather than guessing |
| `sandbox_exec.py` | The Docker sandbox: lint, execute, screenshot, serve, noVNC, CLI fixtures |
| `settings_scan.py` | Resource-guided llama.cpp settings search with thermal guards |
| `manuscript_rubric.py` | The John 1 illuminated-manuscript rubric (the scripture travels with the rules) |
| `audio_loops.py` | Bar-exact seamless loops from a music clip (numpy only): beat estimate, whole-bar cut, equal-power fold, RMS level |
| `imageops.py` | Deterministic band-fill + text draw - the only non-diffusion way to put real type on an image |
| `analyzer.py` | Telemetry-driven llama.cpp tuning recommendations |
| `telemetry_monitor.py` | Async daemon polling llama-server metrics, writes `data/telemetry/{model}.jsonl` |
| `benchmark-configs.py` | ctx × cache × flash-attn sweep, then a prefill-only batch sweep, then a quality check |
| `benchmark_tests.json` | **307 tests in 48 categories** - the general suite's data |
| `web/app.py` | Flask web server + SocketIO - dashboard API, benchmark runner, model pull orchestration, podcast routes |
| `web/podcast_mixer.py` | The podcast mixer: script parsing, bed synthesis, ducking, WAV encode - numpy only |

### Web Layer (`web/`)
| File | Role |
|------|------|
| `web/app.py` | Flask backend: all REST API routes, SocketIO events, benchmark execution, model pull orchestration |
| `web/podcast_mixer.py` | Podcast mixing (see **Podcast Studio** below) |
| `web/shared_llm_benchmark.py` | SharedLLM benchmark logic (reused by web app) |
| `web/arcade_publish.py` | Publishes benchmark games into the standalone arcade service (a `mobilegames` game joins the Family collection) |
| `web/model_tracker.py` | Discovery/seen state and benchmark history per model |
| `web/thermal.py` | Thermal watchdog: throttle hysteresis, abort, pre-test cool-down |
| `web/templates/index.html` | Single-page HTML dashboard (10 hash-routed tabs) |
| `web/static/js/dashboard.js` | Frontend logic: model grid, benchmark runner, search modal, Podcast Studio, SocketIO listeners |
| `web/static/css/style.css` | Styles |

### Configuration & Build
| File | Role |
|------|------|
| `docker-compose.yml` | Service definitions, volumes, network config |
| `Dockerfile.proxy` | Proxy/web builder image (python:3.11-slim + docker-cli + FastAPI deps) |
| `Dockerfile.web` | Web builder image (Flask + SocketIO + dashboard deps) |
| `Dockerfile.audio` | Audio server image (pytorch CUDA + espeak-ng + ffmpeg + OpenVoice) |
| `Dockerfile.llama-server` | llama.cpp server image (CUDA) |
| `Dockerfile.llama-server-prism` | Additive Prism ML llama.cpp image; downloads a pinned release and runs `/prism/llama-server` directly |
| `llama-server-entrypoint.sh` | Entrypoint script for llama-server container |
| `llama-server-flags.py` | llama-server CLI flags configuration |
| `mypy.ini` | mypy config - `disallow_untyped_defs = False` for `web.*` package, `python_version = 3.12` |
| `pyproject.toml` | Ruff config: `line-length = 120`, lints `E,F,W,I,UP,B,SIM,RUF`; pytest config: `testpaths = ["tests"]`, `pythonpath = ["."]`, `asyncio_default_fixture_loop_scope = function`, `addopts = "-q -m 'not live'"`, plus the `markers` and `per-file-ignores` tables |
| `requirements-dev.txt` | Dev deps: `ruff`, `pytest`, `pytest-asyncio`, `types-PyYAML` **plus every runtime import the suite needs** (CI installs only this) |
| `.env` | Secret/token storage (gitignored) - e.g. `HUGGING_FACE_TOKEN` |
| `.env.example` | The required vars a fresh clone cannot start without (`LLAMA_REASONING_BUDGET`, `LLAMA_REASONING_FORMAT`) |

## Critical Patterns & Gotchas

### Per-model engines (`main`, `prism`, `vision`)
- Engine selection is **additive and opt-in**. A model's `<section>.profile.json` may carry
  `"engine": "prism"` or `"engine": "vision"`; absent, empty, unreadable or any other value means
  `main`. The default engine is unchanged, so existing models and `models.ini` sections keep the
  exact main-server behavior they had before Prism or vision existed.
- `alpaca-proxy.py` keeps one generic engine table (`ENGINE_TABLE`, alias `ENGINES`) instead of
  engine-specific branches. Each entry declares its URL, router dir, container and `uses_gpu`
  capability by naming module globals, so runtime/test monkeypatches are honored at call time.
  `gpu_engines()` is the only set used for VRAM budgets, swap-release waits, step-down/OOM
  recovery and `PROXY_HOME_MODEL` eviction; `ENGINE_<NAME>_USES_GPU` can still override main and
  Prism, while vision is governed solely by `VISION_GPU_MODE`.
- `engine` is a harness key, never a llama.cpp preset key. It is stored only in the profile JSON
  overlay, never written into `models.ini`, and is filtered out when settings are split between
  ini and profile. Writing it into an ini would crash-loop llama-server.
- Prism lives in a separate service (`llama-server-prism`), router dir (`.alpaca-router-prism`),
  models.ini and profile namespace. Pull/import/reindex with
  `alpaca-puller.py import <path> --name <n> --engine prism` or
  `alpaca-puller.py reindex --engine prism`; without `--engine`, the puller operates only on main.
  Companions remain main-only. The service is under the compose profile `prism`, so a plain
  `docker compose up -d --build` neither builds nor starts it (a failed fork download must never
  break the main stack); enable it with `docker compose --profile prism up -d llama-server-prism`.
- Vision lives in its own service (`llama-server-vision`), router dir
  (`.alpaca-router-vision`), models.ini/profile namespace and slot cache (`.slots-cache-vision`).
  Pull/import/reindex with `--engine vision`; the puller writes a CPU public section in `cpu`/`auto`
  mode and a GPU public section in `gpu` mode, and in `auto` mode also writes a hidden
  `[alias@gpu]` twin with no router symlink. It never moves or deletes shared `companions/`. An
  existing model can be moved with `alpaca-puller.py migrate <model> --to vision`: the command is
  idempotent, merges the profile, moves the router link, keeps the model name resolving, and
  removes only the stale old link and old profile. There is no compose profile: vision reuses the
  main llama.cpp image, so a plain `docker compose up -d --build` starts it; no service depends on
  it, and its reindex in `alpaca-indexer` is best-effort (`|| true`).
- The proxy resolves a model's engine from its profile and sends chat/completions/embeddings,
  `/models`, slots and related model-scoped calls to that engine's URL. Listings merge all routers;
  image requests use the same Ollama `images` → OpenAI `image_url` transport on every engine. The
  hidden GPU twin has no symlink, so it never appears in `/v1/models` or `/api/tags`. If Prism or
  vision is down, main models stay usable and that engine's models are reported unavailable; an
  optional engine's availability never gates main requests.
- One GPU still holds one model. Before loading on a GPU engine, the proxy unloads models on the
  other GPU engine and reuses the existing swap-release wait and OOM retry logic. In `cpu` mode a
  vision engine is never a peer: its loads do not unload GPU residents, GPU loads do not unload it,
  and VRAM/step-down/home-model logic ignores it. In `gpu` mode it is a full peer. In `auto` mode
  it is a peer only for loads placed on the hidden `@gpu` twin; the decision uses the GGUF plus
  projector file sizes and the same 90% VRAM margin as the existing estimate. VRAM estimates come
  from files on disk, not a parameter-count guess; this matters for Prism ternary quantizations.
- The host-network proxy reaches Prism at `http://localhost:8083` because host port 8082 belongs to
  audio-server. Other compose services use `http://llama-server-prism:8082`. Prism is built from a
  pinned Prism ML release and runs its own binary with explicit flags; it does not use
  `llama-server-entrypoint.sh` or `llama-server-flags.py`.
- The Prism service sets `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1` alongside `GGML_CUDA_DISABLE_GRAPHS=1` so the fork can overcommit the 8 GB card on Linux via CUDA managed memory (like the Windows driver's shared-memory spill): Bonsai PTQ1_0 runs 64K q8_0 KV this way, at full speed until context fills past ~56K, then slower.

### Model Pulling
- Pulls run as **subprocesses** (`alpaca-puller.py pull <model>`) in background threads
- Stop/cancel use `.alpaca-stop/` marker files: `.alpaca-stop/{sanitized_model_name}`
- `_should_stop()` in `alpaca-puller.py` checks marker files and `_STOPPED` flag
- **Important**: Always clean up stop markers on failure/pull completion, or they persist and block future pulls
- Download resume is built-in via HTTP `Range` headers; `--no-resume` forces fresh download
- Hugging Face GGUF imports: single-file download, direct blob copy to Ollama blob store
- Ollama pulls: multi-layer manifest + blob download
- **Companions are shared by filename** (`.alpaca-router/companions/`), and upstream names are
  generic: Gemma 4's projector is `mmproj-F16.gguf`, the same name qwen2.5-vl's uses. A companion
  pull now refuses to replace a same-named file of a different size; pass `--name <distinct-file>`.
  (Before, it deleted the existing file, silently breaking the other model's vision.)
- **A pull rewrites models.ini** (`import_huggingface_gguf` calls `update_models_ini` itself, not just
  `pull_model`). Never let that happen while `settings_scan.py` runs: the scan writes the whole ini
  from its in-memory copy, so the two erase each other's sections. During a scan use
  `alpaca-puller.py pull <hf ref> --name <n> --download-only` (blob + manifest only), then register
  with `sudo docker compose run --rm alpaca-indexer` once the scan is done.
- **A GGUF made on this machine** (for example a mix of two quantizations built with
  `scripts/gguf_mix.py`) is imported with `alpaca-puller.py import <path> --name <n>`, run inside the
  container like any pull: it is hashed and MOVED into the blob store (write it under `/models/partials`
  so the move costs no space), then gets the same manifest, router link, models.ini section and profile
  as a pull. `gguf_mix.py` copies tensors byte for byte (no requantizing): every tensor from the base
  unless its name matches a regex, then from that source.
- **Delete models through the API, never by hand:** dashboard `POST /api/models/delete` → proxy
  `/admin/models/delete` (unloads it, removes the manifest, keeps blobs another manifest shares, drops
  its router link, profiles and models.ini section, reloads the router). If it cannot do the job, fix
  it rather than going around it.
- **A running settings scan owns models.ini** and holds `.alpaca-router/.settings-scan.lock`
  (refreshed on every write, released on exit or SIGTERM; older than an hour = a crashed scan). The
  delete API answers 409 while it is held, and `update_models_ini` skips with a warning instead of
  racing it (skip, not fail: the startup indexer must still exit 0). Before the lock, a section the
  API removed mid-scan would have been written back by the scan's next probe.
- **Reindex inside the container, never on the host.** Router links are relative to the container
  layout (`../models/blobs` = `/models`), so on the host every one of them dangles. A host-side
  `update_models_ini` used to drop the section of every model it could not follow: on 2026-11-09 a
  host-side import wiped models.ini down to the one new model (and gave that model a host-relative
  link the container cannot follow). It now keeps an existing section whose link does not resolve
  and warns; the container's `alpaca-indexer` is still the only correct way to (re)build sections.

### Router Model IDs
- Model IDs in the router use `--` as separator: `qwen3.6-35b-a3b--q4_k_m`
- The proxy stores this in `/admin/runtime` as `backend_model`
- llama-server's `/slots` endpoint **requires** `?model=` query parameter - calling without it returns 400
- Pass the full `backend_model` ID (with `--`) to `/slots` - do NOT strip `--`
- When calling from `alpaca-telemetry`, use `PROXY_URL=http://host.docker.internal:11434` since proxy is on host network

### Telemetry
- `telemetry_monitor.py` runs as async daemon, polls every ~5 seconds
- Fetches from proxy `/admin/runtime` (for model name/backend_model) + llama-server `/props` + `/slots`
- Writes `data/telemetry/{sanitized_model_name}.jsonl`
- Telemetry file lookup: checks exact match, then searches all files for model name substring
- **Gotcha**: When `backend_model` is `None` (model loading/not loaded), skip `/slots` call entirely instead of calling without params
- **Appends are unbuffered and self-repairing.** Each record is one `os.write` of one complete line to an `O_APPEND` fd opened `buffering=0`, and if the file's last byte is not `\n` the new record is prefixed with one. Text-mode `open(..., "a")` buffers in user space, so a kill mid-flush truncates a record mid-key and the next `O_APPEND` seeks to EOF *inside* it - two records on one line. This was not hypothetical: one torn line at `system_idle.jsonl:172` (of 365,326) was failing `/api/telemetry/history` for that model with a 500. The reader skips bad lines rather than failing the file (`skipped_lines`), and the writer prevents new damage.
- **Two independent bounds, so neither can delete the file being appended to.** Age is `prune_old_telemetry()` (mtime older than `TELEMETRY_RETENTION_DAYS`, swept every `TELEMETRY_PRUNE_INTERVAL_S`, once shortly after startup); size is `_rotate_if_oversized()` (`m.jsonl` → `.1` → `.2`, keeping `TELEMETRY_MAX_GENERATIONS`, past `TELEMETRY_MAX_BYTES`). Defaults cap one hot model at ≈ 16 MiB × 4 = 64 MiB; the directory had reached **1.2 GB across 33 files and 42 days** unbounded.
- Rotation failure is contained and logged - housekeeping must never cost a data point.

### Benchmark Suite
- `llm_benchmark_suite.py` (`LLMModelBenchmark`) - benchmarks llama.cpp models directly via `/completion`
- `web/shared_llm_benchmark.py` (`SharedLLMModelBenchmark`) - benchmarks via Ollama proxy and online model providers (`openrouter:`, `huggingface:`, `cloudflare:`, `opencode_zen:`)
- **Game conventions**: games are UI-first (pygame / HTML5 canvas / three.js / raw WebGL). Only
  three CLI games exist - `guess_game`, `text_adventure` (story-driven), `game_checkers_cli`
  (terminal TUI). Every arcade/board game prompt requires scoring + name/initials entry +
  persistent top-5 high-score board (JSON file or localStorage) + score reset to 0 on new game;
  `_has_persistent_scoreboard` enforces all four during grading.
- **Outdated-only runs**: `POST /api/run` with `"outdated_only": true` computes stale test ids
  (hash/prompt mismatch vs `benchmark_tests.json` via `_compute_test_hash`) for the selected
  models and runs only those. Returns `{"status": "No outdated benchmarks"}` when nothing is
  stale. Dashboard button: **⚠ Run Outdated**.
- **Quick Benchmark** (`quick_benchmark` group, listed first in the dashboard): 27 existing tests
  across 13 categories (`QUICK_BENCHMARK_IDS` in `llm_benchmark_suite.py`) for checking a settings
  change or a new model in well under an hour instead of the full suite. It is a *selection*, not a
  category: `expand_benchmark_groups()` in `web/app.py` turns it into real groups + `test_ids`, so
  results file under each test's own category and keep their history and outdated tracking. Other
  groups selected with it run in full; `outdated_only` narrows it. Picked from the stored results
  for **disagreement between models** (keyed tests every model passes - ifeval, knowledge, hle -
  measure nothing and are left out), objective grading, and speed; the frontier_diagnostics set
  is its backbone. Swap a test out when its pass rate across models drifts to 0 or 1.
- **Gap-filling keyed tests** (Nov 2026; answers computed by running code, the schedule
  brute-forced to one solution): `frontier_grounding_absent` (the memo never gives the number, so the
  answer is 0; the traps are 28 = 140-112 and 30) and `frontier_grounding_counterfactual` (the document
  says 410 where habit says 404) are the suite's first grounding/hallucination checks;
  `code_trace_late_binding` and `code_trace_mutable_default` (debugging) test predicting a program's
  output; `logic_schedule` is a unique-solution constraint puzzle. Three `math_hard` items every
  model passed (2^10, a hexagon's angle sum, a diagonal determinant) became `math_hard_last_two_digits`,
  `_inclusion_exclusion` and `_expected_rolls`.
- **New keyed tests are numeric, not multiple choice, unless MC is essential.**
  `rebalance_choice_keys.py` assigns keys greedily over a fixed order, so adding or removing ONE
  letter-keyed test reshuffles most of the others (27 of 39 here), and every rewritten prompt
  re-runs against every model. `test_shipped_file_is_already_rebalanced` catches it.
- **Redundant tests removed (Nov 2026):** `debug_offbyone`, `debug_null_deref`, `debug_data_race`
  and `debug_sql_injection` named the bug in the prompt, while `cr_off_by_one` / `cr_null_deref` /
  `cr_race_condition` / `cr_sql_injection` make the model find the same bug class in real code;
  `game_breakout` duplicated `game_breakout_rt` (both pygame Breakout). Deliberately KEPT: the same
  game in a different language or engine (Space Invaders x6, Pong, Snake, Asteroids), the two mobile
  block puzzles (Family collection, and the deluxe one is a richer spec), and the two Okazaki GPQA
  items (different facts; removing a letter-keyed test also reshuffles the key balance).
- **Sandbox stdin**: CLI games calling `input()` get a scripted `/tmp/stdin.txt` redirect in
  `run_code_once` so they don't EOFError; `pids_limit` is 1024 for UI runs (Chromium), 128 for CLI.
- **SharedLLM Evaluation Tiers**:
  1. FastPath Intent Routing (HA lights, Life360/Geo location, Music Assistant playback, Climate, Raven dispatch)
  2. Librarian Structured Tool Use (Nextcloud directory listing, RAG knowledge search, Geofence checking)
  3. Raven Autonomous Coding (Redis MultiTenantLock, FastAPI async router with Pydantic AST validation, self-healing bug fixes)
  4. Raven Planning & Troubleshooting (Multi-step DAG plan JSON, Music Assistant stream error diagnosis)
  5. Context Retention (Needle in haystack secret token retrieval)
- **Thinking model handling**: Both proxy and direct paths must set `"think": False` in request payload and strip `<think>...</think>` blocks from responses
- `strip_thinking()` regex: `r'<think>.*?</think>\s*'` (non-greedy)
- **Per-benchmark reasoning budgets**: each test carries `reasoning_budget` (2048 heavy / 1024 light / 512 minimal) and an explicit `reasoning_estimate` (tokens a competent model needs for thinking on THAT test; generated by `scripts/gen_reasoning_estimates.py` from task-shape tiers: UI games 4096, runnable-code 3072, deliberate exams 2048, else 1024). **Thinking is decided per MODEL, not per test** (`_effective_thinking`: a profile's `thinking`/`think` toggle, then the benchmark-wide default, then an effective model reasoning budget; with none of those set - the current state of every profile - all tests run thinking-OFF, which is also how SharedLLM calls these models; the per-test `reasoning_budget` no longer switches it on). `_test_num_predict()` returns `base + 2 x reasoning_estimate` when thinking is ON (doubled headroom so think + full answer fit without truncation) and plain base otherwise. Per-result `think`/`reasoning_budget`/`num_predict`/`truncated` fields record which mode ran - fairness note: disabling thinking on light tests can lower scores for reasoning-tuned models.
- **A run that used its whole budget gets a bigger answer phase, not the same one** (`_phase2_num_predict`, `PHASE2_THINKING_HEADROOM`). The nudge retry exists to get an answer out of a run that ran out, so with thinking ON it is granted twice the first cap, clamped into the live window by the same `turn_budget` guard. Handing it the same cap is what kept cutting Inkling 2 Mini off at exactly twice its `num_predict`: it reasons whether or not it is asked to, so the answer phase reasoned again and answered nothing. A run still at its cap after that phase is reported with `truncated: true` rather than passing a cut-off response off as an answer.
- **Grader directive v2**: code/UI prompts append a grading notice ("output ONLY final code in one fenced block or fail"); versioned via `LLMModelBenchmark.GRADER_DIRECTIVE_VERSION`, included in `_compute_test_hash` so `outdated_only` re-runs code/ui tests once after directive changes
- **Code extraction** (`sandbox_exec.py extract_clean_code`): prefers fenced blocks that start like real code over plan-fences, handles truncated final fences (n_predict cap), and strict syntax-only prose indicators - prevents reasoning prose leaking into linted code
- **Language selection chain**: `test.lang` > explicit fence tag (`_fence_lang`) > content sniffing (`_infer_lang`); Python-with-embedded-SQL answers run as python, not piped to sqlite3
- **Online provider un-stick**: empty content + `finish_reason=length` + captured thinking is deterministic exhaustion → one phase-2 direct-answer continuation fires, then the retry loop breaks instead of backing off forever
Results saved to `data/shared_llm_benchmarks/shared_llm_benchmarks_{timestamp}_{proxy|direct}.json`

### Web Dashboard
- Uses SocketIO for real-time pull logs and benchmark progress
- Model list fetched from proxy `/api/tags` or llama-server `/api/tags`
- Model search: queries Ollama `/search` HTML + Hugging Face `/api/models?search=` JSON
- Search modal: "Find & Pull Models" - supports Ollama library, HF GGUF, and precise HF repo lookup (`username/repo`)
- **Browser caching**: Flask must serve `Cache-Control: no-store` for `.js`/`.css` files - use `@app.after_request` decorator
- Model pull triggers: `/api/models/pull` POST → starts background thread → emits SocketIO events

### Objective (Keyed) Benchmark Grading
- Tests carrying an `expected` letter or number are graded against the span the model
  **presented as its answer**, not the whole response. `_answer_windows()` yields, most
  explicit first: a `\boxed{}` value, the text after the last `answer:`/`option:` marker,
  then the closing line. `_extract_choice_letters()` / `_extract_answer_numbers()` read
  the first span that names a candidate; when none does, grading falls back to the old
  whole-response search so an unusual presentation is not failed.
- **Why**: "A" and "I" are ordinary English words and a chain of thought enumerates most
  small numbers, so searching the whole response passed wrong answers whose reasoning
  mentioned the key. That measured the grader, not the model.
- A *declared* span (boxed / after a marker / a response of `_TERSE_ANSWER_WORDS` or
  fewer) counts every value it names. A longer response's closing line can still carry
  working ("7 rounds, so the total is 8"), so only its **last** number is the result.
- **Answer-key balance**: `scripts/rebalance_choice_keys.py` permutes multiple-choice
  options so the keys spread across the letters. Before it, 28 of 36 keyed tests answered
  B or C and a model that always replied "B" scored 39%; now no single letter beats 25%.
  The script is idempotent (options are sorted before the id-seeded shuffle) - run it with
  `--apply` after adding multiple-choice tests, and re-run benchmarks, since rewriting a
  prompt changes its `_compute_test_hash`.

### Grader Versioning
- A functional grader can change while its prompt does not, leaving stored results scored
  by rules that no longer exist. `web/app.py` records this so `outdated_only` re-runs the
  affected tests:
  - `FUNCTIONAL_GRADER_VERSIONS` - per-test-id version; bump a test's entry whenever its
    grading changes materially.
  - `OBJECTIVE_GRADER_VERSION` - applies to every test with an `expected` key.
  - `LLMModelBenchmark.GRADER_DIRECTIVE_VERSION` - the appended code/UI grading notice.
- Logic-puzzle graders check the **conclusion** now, not the vocabulary: `logic_modus`
  needs p false (it is modus *tollens*), `logic_knights` needs A=knight and B=knave,
  `logic_river` needs the goat brought back, `logic_weigh` needs the 3/3/2 split. The old
  checks passed a restatement of the prompt and failed correct answers phrased unusually.
  `_assigns_roles()` matches subjects case-sensitively so the subject "A" is not the article "a",
  and `_CLAUSE_GAP` keeps the wrong-role guard from reading across "and".
- **Nov 2026 false-failure review** (the first Quick Benchmark run): `logic_knights` failed EVERY
  model's correct answer - roles were case-sensitive ("A is a Knight"), and the wrong-role guard read
  the whole response, so walking through "Case 1: A is a knave ... contradiction" failed it. Roles are
  now case-insensitive, markdown/conclusion tables are read, and the wrong-role guard only reads the
  conclusion (after the last therefore/thus/so/conclusion/answer). `frontier_debug_boundary` failed
  every correct fix for lacking a `def main` the prompt never asks for (the sandbox had already
  verified the printed `[3, 5]`); `frontier_refactor_anagrams`, `_api_ticket_contract` and
  `_canvas_signal_lab` had the same kind of trap (unrequested `main`, `isinstance` only, `clearRect`/
  `fillRect`). `frontier_reasoning_label_swaps` was ill-posed ("without looking", no swap sequence
  guarantees correct labels) and now says which box holds apples. **Rule for code-test graders: check
  what the prompt requires, never one way of writing it; the sandbox checks behaviour.**

### Tuned profiles (llama.cpp b12211, RTX 4060 8 GB, 30 GB RAM) - 2026-11-09
Measured by `settings_scan.py` (decode tok/s on the long probe; peak VRAM incl. everything on the card)
and scored by the 27-test Quick Benchmark (thinking off unless noted; re-graded after the false-failure
fixes). Winners are in models.ini and mirrored to each `.profile.json`; the Model Profiles tab shows
every config tried ("Settings Scan Results").

| Model | Winning config | Decode tok/s (was) | Peak VRAM | Quick Benchmark |
|---|---|---|---|---|
| kwaipilot-kat-coder-v2.5-dev (35B-A3B MoE) | 64K q8 · ngl 40 · n-cpu-moe 37 · moe-cache 2048 MiB / cpu-share 0.5 | **32.2** (13.4 at 64K q4) | 6.4 GB | **22/27 (79)** |
| qwen3.6-35b-a3b (MoE, MTP) | 64K q8 · ngl 26 · n-cpu-moe 34 · moe-cache 512 / 0.5 · draft-mtp 3 | 25.2 (24.5) | 6.5 GB | 20/27 (73) |
| ornith-1.5-35b (MoE, MTP) | 64K q8 · ngl 99 · n-cpu-moe 34 · draft-mtp 3 (no room for a cache) | 24.1 (same config) | 7.2 GB | 20/27 (73) |
| ornith-1.5-9b (dense) | unchanged: 8K q4 · ngl 26 (scan skipped by the thermal stop) | 16.7 in the benchmark | - | 20/27 (75) |
| gemma-4-26b-a4b (MoE, vision, MTP drafter) | reindex defaults: 98K q4 · n-cpu-moe 40 (scan blocked by the GGUF-array bug, since fixed) | 27.7 in the benchmark | - | 21/27 (76) · vision 7/8 |
| lfm2.5-24b-a2b (MoE, always thinks) | reindex defaults; profile `thinking=true` | 24.9 in the benchmark | - | 23/27 (84) **with thinking on** |
| muse-glimmer-30b (dense) | 64K q8 · ngl 14 | 2.3 (was 32K q4 · ngl 24) | 5.2 GB | cut from the benchmark (too slow) |
| qwen3.8-27b (dense, hybrid attention) | unchanged: 32K f16 · ngl 24 · MTP (scan failed under the old KV over-estimate) | - | - | cut from the benchmark (too slow) |
| qwen2.5-vl-7b (vision) | unchanged | - | - | vision 7/8 |
| inkling-2-mini (looped MoE, 2026-11-24) | IQ3 core / Q4 outer, 32K q8, looped layers on GPU, op-offload off, 1 slot | 28.8 (prefill 98) | 7.7 GB | 21/27 (mean 94.4) **thinking on** |

- **The MoE layout that wins on this card:** every layer on the GPU, the experts of most layers in RAM
  (`n-cpu-moe`), and the spare VRAM as an expert cache. It took kat-coder from 13 to 32 tok/s.
- **Still to re-scan** with the fixed scanner (array parsing, hybrid KV estimate, every-layer-on-GPU
  candidate for configs that already offload experts): gemma-4, lfm2.5, qwen3.6, ornith-35b,
  qwen3.8-27b, ornith-9b.
- **SharedLLM roles (2026-11-09):** assistant, coding, librarian and default = kat-coder (best
  thinking-off score, fastest, 35B-class, and one model for every text role means no swaps -
  `max_loaded_models` is 1); vision OCR stays qwen2.5-vl (Gemma 4 ties it at 7/8). Set through the
  identity settings API the SharedLLM UI uses, mirrored in its `.env`. Previous: assistant/coding
  qwen3-6-35b-a3b-ud-iq4-nl-mtp, librarian ornith-1-5-9b-q4-k-m, DEFAULT_MODEL ornith:9b-q4_K_M.

### Inkling 2 Mini (looped MoE, `inkling2_loop`) - 2026-11-24
- **Build:** needs llama.cpp with #32694, #32704 and #32855 (b12708 has all three; b12211 has none).
  The server runs `localhost/llama.cpp:server-cuda12-b12708-sm89`, built by `scripts/build-llama-image.sh`
  and selected with `LLAMA_BASE_IMAGE` in `.env`.
- **File:** `inkling-2-mini:iq3core-q4outer`, made by `scripts/gguf_mix.py` from Unsloth's UD-IQ3_XXS
  (base) with the outer layers' experts (`^blk\.([0-5]|1[89])\.ffn_.*_exps\.`) from UD-Q4_K_XL, then
  `alpaca-puller.py import`. 13.0 GB.
- **Layout that fits 8 GB and is correct:** every layer on the GPU, all twelve looped layers (6-17)
  including their experts, the experts of layers 0-5 and 18-23 in RAM
  (`override-tensor = blk\.([0-5]|1[89]|2[0-3])\.ffn_.*_exps\.=CPU`), `op-offload = false`,
  `threads = 8`, `threads-batch = 16`, `ubatch-size = 64`, `batch-size = 64`, q8_0 KV, 32K context,
  `load-mode = mlock`, `parallel = 1`. Peak VRAM 7.7 GB.
- **Never put a looped layer's experts in RAM with op-offload on:** the looped layers share weights
  across three passes, and stock op-offload stages a copy per pass (~590 MiB of VRAM per such layer,
  which is what OOM'd the first load) and is reported to give NaN perplexity.
- **Speed (one slot, nothing else on the card):** decode 28.8 tok/s at a short prompt, 27.3 at 5.4K
  tokens; prefill 98 tok/s at 5.4K (52 before the layout and thread changes). Prefill is the weak
  spot: about a third of kat-coder's, so a ~6.5K-token voice prompt would take about a minute cold.
  Out-of-tree patches (github.com/tmtsolutions23/inkling-8gb: per-split copies for shared weights,
  chunked attention bias) report ~260-320 tok/s prefill on 8 GB; not applied.
- **Quick Benchmark (thinking on, 2026-11-24):** 21/27, mean 94.4 (kat-coder 22/27, mean 79, thinking off); every
  keyed question right; misses were instruction_adherence (a wrong short answer, not truncation) and
  frontier_api_ticket_contract (68). Every test finished well under its cap.
- **It always reasons.** With thinking off it reasons in the visible answer and the benchmark's
  answer budget cuts it off (every failure hit exactly 2x its `num_predict`). Its profile sets
  `thinking: true`, like lfm2.5; with it on, llama.cpp splits the reasoning into the thinking field.
- **Benchmarking it is never alone on this box:** Guardian's image checks (qwen2.5-vl) and voice
  (kat-coder) keep arriving, and `max_loaded_models` is 1, so each one swaps Inkling out or waits up
  to 300 s for it (16 vision load attempts and 6 voice requests during one run). With two slots the
  second slot also took other work and halved decode (16 tok/s measured beside the benchmark). Read
  scores and speeds from a run as "under household load", measure speed on one slot when idle, and
  expect image checks to be delayed while a benchmark holds the card.

### Single-file bind mounts go stale on `git pull`
`alpaca-puller.py` and the other top-level files are bind-mounted into `alpaca-web` one file at a
time. `git pull` replaces a file (new inode), and the container keeps the old one until it restarts:
on 2026-11-24 the container still lacked `alpaca-puller.py import` after the pull that added it.
After pulling, restart the bind-mounted services (`./scripts/restart-when-idle.sh`) before using a
changed file in them; `web/` and `data/` are directory mounts and are not affected.

### Home model (`PROXY_HOME_MODEL`)
- The card holds one model, so a vision job (Guardian's image check) or a benchmark swaps the
  household's chat model out and the next question waits out a reload (24 s on 2026-11-15). With
  `PROXY_HOME_MODEL` set (in `.env`; empty = off), `home_model_return_loop` loads it back once the
  server has been quiet for `PROXY_HOME_MODEL_RETURN_S` (60) - or 30 min after benchmark traffic
  (`X-Request-Source` containing "benchmark"), so a run is not made to swap back and forth. It never
  loads into an empty card, over requests in flight, during an image generation or a settings scan.

### Model swaps wait for the old model's VRAM (`PROXY_SWAP_RELEASE_TIMEOUT_S`)
- **Why:** the router's `unload` returns before the outgoing instance has exited and CUDA has its memory
  back. Loading the next model at once OOM'd it on the 8 GB card, the proxy called that a crash of the *new*
  model (restart, VRAM step-down, safe settings), and every swap cost about a minute. By 2026-11-22
  qwen2.5-vl--7b had 73 step-downs, most of them from swaps, and always loaded on degraded settings.
- **What:** after unloading, `_ensure_model_impl` calls `wait_for_models_released`: the old model must be
  neither `loaded` nor `loading` in `/models` AND GPU memory used (`_get_gpu_vram_used_mib`, nvidia-smi in
  llama-server, never a made-up fallback) must be within `PROXY_SWAP_IDLE_VRAM_SLACK_MIB` (512) of the idle
  baseline, or, before a baseline is learned, have fallen `PROXY_SWAP_MIN_RELEASE_DROP_MIB` (512) below the
  pre-unload reading and held still for two polls (`PROXY_SWAP_RELEASE_POLL_S`, 0.5 s). The baseline is the
  lowest reading seen at a release. Unreadable VRAM falls back to the router's word. The wait gives up after
  `PROXY_SWAP_RELEASE_TIMEOUT_S` (30 s) with a warning and loads anyway.
- **An OOM in a load that started after that timeout is not the new model's fault:** no crashed flag, no
  MTP/safe-settings escalation, no step-down, no restart. The proxy waits for the release again and retries
  the same load once; only a failure with the card otherwise free goes through the normal crash recovery.
- **Resetting learned state** (never automatic, not even at startup): `POST /admin/models/reset-learned-state`
  with `{"model": "qwen2.5-vl--7b"}` clears the model's `.vram-downgrades.json` entry, safe-settings mark,
  MTP-incompatible mark and crashed flag (pick some with `"kinds": ["vram_downgrades", "safe_settings",
  "mtp_incompatible", "crashed"]`). The response lists what was cleared. Clearing a safe-settings or MTP mark
  rewrites models.ini through `update_models_ini` (skipped while a settings scan holds its lock).

### GPU placement is the model's own (vision excepted)
- **Only vision models may move between CPU and GPU at runtime.** That is the vision engine's
  `VISION_GPU_MODE` / hidden `@gpu`-twin choice. For every other model the persisted preset
  (`n-gpu-layers`, `cache-type-k/v`, `ctx-size`, flash attention) is the only authority:
  `runtime_gpu_override_allowed(engine)` is `engine == ENGINE_VISION`, and it gates every runtime
  rewrite - the dense-model VRAM budget, the KV-cache/ctx ladder, the Safe Settings escalation and
  the OOM CPU fallback. A CPU-configured model (`n-gpu-layers = 0`) is never raised to GPU layers.
- **Why:** the proxy used to "budget" VRAM at load time. On 2026-11-30 it reloaded a 1-bit Bonsai
  (6 GB file, `ngl 99`, q8_0 KV) with 5 GPU layers and q4_0 KV mid-mission (26 tok/s prompt
  processing instead of ~490), and pushed a CPU-configured VL model to 28 GPU layers, taking
  2.4 GB and displacing the resident model. The estimate behind it charged ~47.6 GB for a 6 GB
  file because it counted the hidden dimension for KV on a low-bit ternary quant.
- **What happens instead:** a model that does not fit gets the card freed (peer unload + release
  wait, the swap path above), then loads with its own settings. If it still fails, the proxy logs
  `logger.critical` and raises HTTP 500 with a clear detail (`_raise_load_failure_for_engine`);
  nothing is silently degraded. MTP disable on a crash is still allowed for non-vision models: it
  reverts the proxy's own auto-detected speculative decoding, not a placement/quality choice.
- **The estimate is vision-only now** (`_estimate_vram_mib` <- `_compute_safe_n_gpu_layers` <-
  `_budget_dense_model_vram`, called only at the two vision-gated sites). Weights come from the
  real GGUF file size and KV from the attention geometry (head_count/head_count_kv, key/value
  length, `full_attention_interval`, sliding window), so low-bit/ternary quants are sized
  correctly. `.vram-downgrades.json` is **advisory only**: it feeds the Recommendations UI and
  `reset-learned-state`; no load path reads it, so a stale step-down counter cannot resurrect an
  old override after a restart.
- **A CPU-configured section is written with `device = none`** (`alpaca-puller.py`
  `update_models_ini`), so llama.cpp registers no GPU device at all and the model cannot allocate
  (or displace a resident model's) VRAM. This covers main/prism CPU sections and vision
  cpu/auto public sections; the hidden `@gpu` twin never carries it. `device` is in
  `LLAMA_PRESET_KEYS`, and `--device none` is verified present in the main image (b12708) and the
  Prism fork (prism-b12232).

### Prompt keeper (`PROXY_PROMPT_KEEPER`, on by default)
- **Why:** kat-coder and the qwen3.5/3.6 MoEs are hybrid (recurrent layers), so llama-server cannot reuse an
  arbitrary cached prefix: it rolls a slot back only to a saved context checkpoint at or before the first token
  that differs, and it leaves one checkpoint near the end of each prompt. Jarvis's voice questions share a long
  fixed system prompt (persona + tool guide, ~3,800 tokens) but not the rest, so every spoken question re-read
  the whole prompt: 27 s on 2026-11-17 (4,700 tokens at 180 tok/s).
- **What:** the chat handlers remember, per model, the latest system prompt of at least
  `PROXY_PROMPT_KEEPER_MIN_CHARS` (6000) characters, as sent (after the proxy's thinking defaults). Only one per
  model: two prompts take turns in the same slot, and warming one throws away the other's checkpoint. Any other
  inference marks them stale; once the server has been quiet for `PROXY_PROMPT_KEEPER_IDLE_S` (8 s) the keeper
  replays the caller's own request with the question "." and one token, through the proxy itself (header
  `x-alpaca-prompt-keeper`, the caller's request source). Its checkpoint lands just before the end of the system
  prompt, so the next question reads only its own part: measured 27 s -> about 7 s. It never loads a model,
  waits for work in flight, images and settings scans, and saves no conversation file for its replay.
- **Checkpoints live in the writing engine's mount, not one shared dir.** `save_slot_cache`, `restore_slot_cache`
  and `prune_slots_cache` resolve the directory from `engine_for_backend_model`: main = `SLOTS_CACHE_DIR`
  (`/slots-cache`, `./.slots-cache` on the host), Prism = `PRISM_SLOTS_CACHE_DIR` (`/slots-cache-prism`,
  `./.slots-cache-prism`). The proxy now mounts both read-write. Prism's llama-server inherited
  `slot-save-path = /slots-cache` from the puller's `[*]` defaults, so when it saved a checkpoint the file landed
  in *its* mount while the proxy looked in the main one: restore never found it (new save every request) and prune
  never deleted it. In one benchmark run 95 files x ~600 MB filled 58 GB of a 476 GB disk.
- **Both count and total bytes are bounded, per engine dir.** After every successful save, and once at proxy
  startup for every engine (`prune_all_slot_caches`), files older than the rest are deleted until the dir holds at
  most 15 files *and* at most `PROXY_SLOTS_CACHE_MAX_GB` (default 6) of bytes. The byte cap caught what the count
  cap could not: a handful of 64K checkpoints is already gigabytes.
- **No save on a nearly full filesystem.** `save_slot_cache` calls `shutil.disk_usage` on the target engine dir
  first and skips with a warning when it has less than `PROXY_SLOTS_CACHE_MIN_FREE_GB` (default 10) free. A save
  that cannot be sized is skipped too; housekeeping must never be what fills the disk.
- **Needs in models.ini** for the model it serves: `checkpoint-min-step = 512` (the default 8192 refuses a new
  checkpoint near an older one, so the replay's checkpoint is never made) and `ctx-checkpoints = 8` (every
  conversation file holds all of a slot's checkpoints, ~63 MiB each for kat-coder; 16 made 650 MB files).
- **The caller's side:** the system message must be the same for every question. SharedLLM sends the time, the
  speaker, the voice satellite's note and the retrieved context with the question, not in the system message.

### Voice pre-empts background work (`PROXY_PREEMPT_LOW_FOR_HIGH`, on by default)
- **Why:** on 2026-11-23 an opencode job on kat-coder (39K-token prompt, over 3 minutes of prefill) held one
  slot while two voice questions came in. The free slot ran at about half speed because both slots share the
  GPU, the second question queued 92 s, and the Echo gave up. Priority only ordered the queue; a LOW request
  already running was never interrupted.
- **What:** each admitted request is registered with its priority (`register_inflight_request`). When a HIGH or
  CRITICAL request reaches the head of the queue or claims a slot, every LOW request in flight on that backend is
  aborted (`preempt_low_requests`): the upstream stream is closed, so llama-server cancels the task. The LOW
  client gets 503 + `Retry-After` (`PROXY_PREEMPT_RETRY_AFTER_S`, 30) and `{"error": {"type": "preempted"}}`, or
  that error as the last chunk when it was already streaming. While a HIGH request is queued or running, new LOW
  requests wait. NORMAL, HIGH and prompt-keeper requests are never aborted. The slot is released by the existing
  lease, once.
- **LOW** means a source in `_LOW_PRIORITY_SOURCES` (opencode, cline, shared-llm/raven, benchmark...) or
  `X-Priority: low`. A client that sends no `x-request-source` is NORMAL, so local coding agents must send one
  (opencode: `"headers": {"x-request-source": "opencode"}` on the provider).
- `GET /admin/context?model=` reports a model's live `n_ctx`, `n_ctx_per_slot` and `slots` without loading it
  (only asks `/props?model=` when `router_model_state` says loaded; 30 s cache). Raven sizes its context from it.

### llama.cpp Preset Keys (models.ini)
- `llama-server --models-preset` **rejects keys that are not its own arguments and the
  container then crash-loops.** `web/app.py` holds `LLAMA_PRESET_KEYS`; `split_preset_settings()`
  sends only those to `models.ini` and everything else to the `<section>.profile.json`
  overlay, which the proxy and `llm_benchmark_suite.py` read alongside the ini. Saving a
  profile also sweeps a stale harness key out of the section.
- `thinking` is the key that motivated this: it is a harness toggle, not a llama.cpp flag,
  and the profile editor used to write it straight into `models.ini`.
- Preset keys are long options without the dashes (`ctx-size`, `n-gpu-layers`); short names
  and `LLAMA_ARG_*` env names also work. `[*]` is the defaults section.
- **`reasoning-budget` / `reasoning-format` are preset keys, and a model's own value wins.**
  Every generated `models.ini` carries the Settings-UI values (`LLAMA_REASONING_BUDGET` /
  `LLAMA_REASONING_FORMAT`) in `[*]`; a model section with its own `reasoning-budget` (from the
  profile) overrides them. The engines deliberately do **not** pass `--reasoning-budget` /
  `--reasoning-format` on their command lines: llama.cpp lets a command line flag outrank a
  model's preset, which silently ignored every per-model budget on main, Prism and vision.
  `llama-server-flags.py` still validates both values at main-engine startup (the budget must be an
  integer) and refuses to start without them - it only stopped *emitting* them; the values stay
  required because the puller writes them into every engine's `models.ini`, so a stack started
  without them would generate an ini with no reasoning defaults.
  Saving the Settings-UI values regenerates all three engines' `models.ini` (POST
  `/api/settings/llm-server`), which each engine picks up at its next model load. Verify with
  the spawn args in `docker logs llama-server-prism` (the `[*]` value appears at load, and a
  model with its own budget shows that one instead).
- Flags worth knowing, exposed in the Model Profiles editor: `cache-reuse` (min chunk
  reused from the prompt cache via KV shifting, 0 = off), `batch-size` / `ubatch-size`
  (llama.cpp defaults 2048 / 512), `swa-full`, `split-mode`, `spec-draft-n-min`,
  `n-cpu-moe` (**MoE layers kept in RAM - not a thread count**), `moe-cache-mib` (a VRAM
  cache for the hot experts `n-cpu-moe` keeps in RAM; 0 = off) and `moe-cache-cpu-share`
  (0-1, share of cache misses the CPU computes instead of uploading; **new in b12233**,
  so a preset carrying it crash-loops an older image).
- **`reasoning-effort` is a harness-only profile key**, not a preset: the proxy reads it
  from the model's own engine `<alias>.profile.json` and sends it per request as
  `chat_template_kwargs.reasoning_effort` (explicit caller effort wins). The puller and
  the profile editor strip it from `models.ini`.
- **`reasoning-effort-levels` is another harness-only profile key**: an ordered list of the
  named efforts a chat template accepts, lowest to highest (e.g. `["low","medium","xhigh"]`).
  When declared, numeric efforts (including numeric strings) map by
  `min(int(effort * len(levels)), len(levels) - 1)` clamped to the list, a listed string passes
  unchanged, and an unsupported string is dropped in favour of the profile `reasoning-effort`
  default. Without it, efforts pass through unchanged - templates that need numbers keep
  getting numbers. The puller and profile editor keep the key out of `models.ini`.
- **`thinking-off-effort` is a harness-only profile key** for models whose chat template
  leaks reasoning into `content` when thinking is disabled. When present, a `think=False` /
  `enable_thinking: false` request keeps `thinking` enabled and sends this value as
  `chat_template_kwargs.reasoning_effort` instead. An explicit caller effort still wins; if
  the profile also declares `reasoning-effort-levels`, the effort is mapped through those
  named levels like any other effort. Without the key, think=False disables thinking exactly
  as it does for every other model. The puller and profile editor keep the key out of
  `models.ini`.
- **`mmap` / `mlock` are not preset keys.** llama.cpp replaced `--mmap`/`--no-mmap`/`--mlock`
  with `--load-mode` (`auto|mmap|mlock|mmap+mlock`); saving a profile sweeps them out of the
  section and reindex maps an old `mlock=false` to `load-mode = mmap`.
- **Checking a new llama.cpp build for flag changes:** fetch `common/arg.cpp` at both tags and
  diff the `"--flag"` sets; also check every `LLAMA_PRESET_KEYS` entry still exists upstream
  (that is how the dead `mmap`/`mlock` were found). `Dockerfile.llama-server` is **pinned to a
  build** (`server-cuda12-b12211`, overridable with `LLAMA_BASE_IMAGE` in `.env`; this box runs `localhost/llama.cpp:server-cuda12-b12708-sm89` from `scripts/build-llama-image.sh b12708`, built from source because Inkling 2 Mini needs b12708 and the newest pinned official image is b12679; b12708 dropped `--defrag-thold`, so it is out of `LLAMA_PRESET_KEYS`): upgrade by bumping that tag, after checking the flag diff. The
  moving `server-cuda12` tag bit us: `docker compose up -d --build alpaca-proxy` also rebuilds its
  dependency llama-server, from whatever `server-cuda12` the local cache held (b12019), and the old
  preset parser rejected `moe-cache-cpu-share` and crash-looped. Rebuild one service with
  `--no-deps` when you mean one service.
- **`settings_scan.py` KV estimate reads the attention layout** (`kv_cache_mb`): qwen35/qwen35moe
  GGUFs carry `full_attention_interval = 4` (only one layer in four keeps a KV cache), and
  sliding-window models (`muse-glimmer`: `sliding_window = 2048`, pattern 4) cap three layers in four
  at the window. Counting every layer at full context charged qwen3.8-27b ~9.3 GB of KV at 64K q8
  instead of ~2.3 GB: the scan chose 0 GPU layers, the guard blocked even that, and the 32K retry ran
  almost entirely on the CPU until the thermal stop.
- **`settings_scan.py` and MoE:** the guard and hill estimates subtract the experts of the
  `n-cpu-moe` layers that are on the GPU (`gpu_weights_mb`; llama.cpp offloads the *last* ngl
  layers, `n-cpu-moe` covers the *first* N), so ngl=99 + n-cpu-moe is no longer blocked as
  "the whole file in VRAM". A working config that offloads experts gets a `moe-cache-mib` probe
  sized from its **measured** peak VRAM (80% of the headroom, 256 MiB steps), with and without
  `moe-cache-cpu-share 0.5`. The model's pre-scan config is always probed too
  (`incumbent_candidate`, same rung only), so a scan cannot replace a tuned profile with a
  slower one, and the winner is written over a pre-hill snapshot so a losing probe's keys
  never leak into the saved profile.
- **Settings-scan results are in the dashboard:** Model Profiles → "⚙️ Settings Scan Results"
  (`GET /api/settings-scans`) reads every `data/llm_benchmarks/settings_scan*.json`, oldest first, so
  a newer scan's winner replaces an older one, and lists each model's winner with every config it
  tried. Probe responses (the generated code) stay on disk. Use a distinct `--out` per scan run:
  the file name is how the card tells runs apart.
  Also available in presets but not in the editor: `cache-ram`, `ctx-checkpoints`,
  `checkpoint-min-step`, `kv-unified-per-slot`, `cache-idle-slots`, `context-shift`,
  `chat-template-kwargs` (e.g. `{"reasoning_effort": "high"}`).
- `benchmark-configs.py` sweeps ctx x cache x flash-attn, then sweeps `batch-size` /
  `ubatch-size` at the winner. Batch sizes only change **prefill**, so that stage times a
  ~2k-token prompt with one token of output - the first stage's one-line prompt cannot
  tell the settings apart. The chosen config is applied and the backend restarted *before*
  the quality suite runs (it previously scored the restored original config).

### Image Studio / stable-diffusion.cpp
- sd-server's OpenAI-compatible routes read only `prompt`, `n`, `size`, `output_format`
  and `output_compression`. **Every quality control - steps, CFG, seed, sampler,
  scheduler, negative prompt, denoise strength, diffusion cache, highres fix - reaches the
  sampler only inside an `<sd_cpp_extra_args>` JSON block embedded in the prompt**, which
  the server parses and strips before generating. Sent as plain fields they are silently
  ignored: the request succeeds and the settings do nothing.
- The proxy translates the OpenAI-shaped fields into that block:
  `extract_sd_native_params()` maps them to the native schema (`sample_params.sample_steps`,
  `sample_params.guidance.txt_cfg`, `hires.*`, ...) and `apply_sd_native_params()` merges
  them into the prompt. A block the caller already embedded wins on conflicts.
  `_flatten_sd_native_params()` is the fallback for an sd-server too old to parse the block,
  chosen by probing `GET /sdcpp/v1/capabilities` (`get_sd_capabilities()`, cached 60s).
- `GET /v1/images/capabilities` (proxy) / `/api/sd/capabilities` (web) expose the engine's
  samplers, schedulers, upscalers, LoRAs and defaults. The Image Studio's advanced drawer
  is filled from it, so it only offers options the running build has.
- The studio rolls a concrete seed when the field is `-1` (the engine never reports which
  random seed it used), shows it on each result card with **♻ Reuse**, keeps previous
  renders in the gallery instead of wiping it, and offers **🎨 Refine** to send a result
  straight back into the Photo Editor.

### Podcast Studio (`#view-podcast` tab, `web/podcast_mixer.py` + 4 `/api/podcast/*` routes)
**Thesis: stop asking a song generator to do a bed's job.** A podcast bed is a narrow job
(sustained harmony, gentle pulse, nothing competing with speech) = textbook procedural synthesis.
MusicGen is a *song* generator: a 30 s training window, 32 kHz output, CC-BY-NC, sharing the 8 GB
card with llama-server and sd-server. Ten minutes of bed is the one thing it does worst.

1. **Bed = PROCEDURAL SYNTHESIS** at **24000 Hz to match Kokoro**, so nothing resamples. Five
   presets; three detuned partials per chord tone (±4 cents = shimmer, not wobble), an optional
   pitch-swept pulse, a one-pole lowpass, a 0.07 Hz tremolo, deterministic in `seed`.
2. **Theme sting = MusicGen at native ≤30 s** (where a generative model earns its keep). Only the
   ~10 s tail needs a 32k→24k linear resample.
3. **The encode must not peak-normalise.** `audio_server._wav_bytes` does, which would re-boost
   the quiet bed over the speech - which is why the mixer has its own encoder.

- Routes: `GET /api/podcast/status`, `GET /api/podcast/voices`, `POST /api/podcast/draft`
  (the proxy writes the script), `POST /api/podcast/render` (the mixer).
- **The mixer lives in `web/`, not `audio_server.py`**, because `web/` is bind-mounted read-only
  (an idle-safe restart is enough) whereas `audio_server.py` is COPYed into a 2 GB pytorch image.
  `Dockerfile.web` has no ffmpeg and does not need one: decode/loop/crossfade/duck/resample/sum
  are all numpy-vectorizable, and `wave` is stdlib.
- `mix_podcast` warns on a **cross-gender clone** - OpenVoice transfers timbre badly across
  gender, so the roster carries `source_gender` and the panel labels such an option rather than
  silently offering it.
- **The MusicGen 1500-token clamp is silent.** `max_new_tokens = min(duration_s*50, 1500)`, so a
  180 s request returns 200 with 30 s of audio. The only tell is
  `meta.duration_s < meta.requested_duration_s`; the render route warns when it sees that.

### Piper voices (`POST /api/tts` with `voice: "piper:<name>"`)
- So Jarvis can send every voice it uses here, the audio server also speaks Piper (`piper-tts==1.8.0`,
  pinned in `Dockerfile.audio`, onnxruntime on the CPU; it never touches the GPU, Kokoro or `_lock`).
- Voice files are `<name>.onnx` + `<name>.onnx.json` in `PIPER_VOICES_DIR` (container
  `/data/voices/piper`, bind-mounted read-only from `${PIPER_VOICES_HOST_DIR:-./data/piper-voices}`).
  A `.onnx` without its `.json` is not listed. Each voice loads once and stays cached.
- Same response shape as Kokoro (`meta.engine = "piper"`, `meta.voice = "piper:<name>"`); the WAV is at
  the voice's own rate (22050 Hz for medium voices), never resampled. `speed` maps to `length_scale`.
- Text goes through `tts_text` like Kokoro (scripture, dates, lexicon replacements); misaki IPA links
  `[word](/ipa/)` are reduced to the word, since Piper would read them aloud.
- A blend containing a piper voice, or any `clone*` parameter with one, is a 400. An unknown name is a
  400 listing the voices that exist. A missing package or directory is a 503; Kokoro is unaffected.
- `/health` lists them under `piper.voices`, not `tts.voices`: that list feeds the podcast mixer, which
  works at Kokoro's 24 kHz.

### Base-voice pairing (`voice_clone.py` → `POST /api/tts`, `PATCH /api/voices/{pid}`)
- **The base voice is a pitch decision, and every wrong one is audible.** `correct_pitch` runs a
  phase vocoder over the *whole* render to slide it onto the profile's `median_f0_hz`. A base
  voice 2.6 semitones off means the entire narration is sung through a vocoder, which is a worse
  artefact than the timbre the vocoder was there to fix. So with a clone in play and no
  `voice` in the request, the server picks the Kokoro voice that needs the least correction
  (`pair_base_voice`), not a hardcoded default that happens to be wrong for most speakers.
- **"Free" is a hard band, not a ranking preference.** `PAIRING_MAX_SEMITONES = 0.5` - the same
  quarter-tone `correct_pitch` refuses to act on. Any voice inside it outranks a closer one
  outside it, because inside means `correct_pitch` does not run at all. Ties break on
  |semitones|, and the sort is total so registry order can never change the answer.
- **Inside the free band, similarity decides.** A 15 s probe and a real narration disagree by
  more than the gaps between free candidates: on the enrolled profile `af_bella` probed at
  -0.03 st and `am_liam` at +0.16, but on narration `af_bella` needed -0.9 st of vocoder and
  `am_liam` none, and `am_liam` scored 0.930 similarity to `af_bella`'s 0.910. So the probe also
  records `clone_similarity` of its converted audio (cached with the F0; a cache without it is
  re-measured once), free voices rank by it, and pitch only orders voices that are not free or
  could not be compared. A voice outside the band never wins on similarity.
- **Delivery counts, not just timbre.** The converter keeps the base voice's pace and intonation.
  On the enrolled profile (3.93 words/s, 11.9 st range) `af_nicole` had the best timbre score
  (0.933) but read at 3.36 words/s with 4.8 st, slow and flat. So probes also store the base
  voice's `prosody` (words/s over speech only, pYIN 10-90% range in semitones), the speaker's is
  measured from their takes (`speaker_prosody`, cached as `prosody.json` in the profile), and free
  candidates rank on `delivery_mismatch`: timbre, pace and intonation, each in a just-noticeable
  unit, summed.
- **`clone_highband_hz` is a cleanliness/likeness trade, measured.** OpenVoice's decoder smears
  harmonics above ~2 kHz and leaves steady tones there (heard as a metallic "digital echo"; the
  20-500 ms `echo_r` check does not see it). `band_blend` keeps the converted audio below the
  cutoff and the clean Kokoro source above it (complementary linear-phase FIRs, source aligned by
  cross-correlation). It removes the artefact, but similarity to the speaker fell from 0.93 to
  0.64 (2.5 kHz) / 0.70 (3.5 kHz) against 0.49 for plain Kokoro: much of what the reference
  encoder hears as the speaker is in the band the decoder smears. Off by default.
- **The WavMark watermark is not the distortion.** Applied alone to clean speech its residual is
  53 dB below the signal.
- **`checks: true` on `/api/tts` measures the result** (`narration_checks`): `echo_r` is the peak
  speech autocorrelation at 20-500 ms lags, and `steadiness_min` / `largest_shift_at_s` is the
  lowest timbre cosine between neighbouring 3 s windows, which is where a voice change shows.
- **`clone_unit: "paragraph"` converts a paragraph in one pass.** The default (`"chunk"`)
  converts each synthesized piece separately, which lets timbre move at every seam. Paragraph
  mode joins the paragraph's Kokoro speech (with its sentence pauses) and converts it once.
- **Gender is not a filter.** `pair_base_voice` measures every voice in the 28-voice registry,
  af_* and am_* together, and prefers the one that lands nearest the speaker *after* conversion.
  A wrong guess about gender is no reason to exclude a voice that lands where the speaker is.
- **The ranking is on converted pitch, which is not the same number as base pitch.**
  `converted_voice_f0` renders a short `_SOURCE_SCRIPT` in the candidate, runs it through
  `convert` at the request's `tau`, and measures the result - because the converter does not
  preserve the base voice's register, and by how much depends on the voice in a way that is
  **not monotonic in that voice's own pitch**. Measured on a real profile, `am_echo` speaks
  9.1 Hz *above* its own 106.9 Hz base while `am_liam` speaks 20.6 Hz *below* its 125.5 Hz one,
  and `af_nicole` 49.5 Hz below its 151.2. Ranking on base pitch therefore picks the voice that
  then has to be vocoded by two semitones - worse than the hardcoded default the pairing was
  written to replace. This is the same audio `correct_pitch` measures afterwards, so the
  measurement is the one the correction is actually applied to.
- **The measurement is cached per voice *and* per profile, so the first pairing is slow.**
  `converted_voice_f0` stores `{"base_f0_hz", "converted_f0_hz"}` in
  `VOICES_DIR/_sources/{key}~{pid}.converted.f0` (`key` is the `source_se` scheme; `~pid` because
  the same voice converts differently for every speaker). Every pairing after the first is a file
  read. An unreadable cache is re-measured, an unwritable one is a warning, and neither is fatal.
  `PAIRING_PROBE_S = 15.0` bounds the probe, because a median F0 over fifteen seconds is as stable
  as one over thirty and pairing converts *every* candidate once.
- **Three overrides, in this order:** an explicit `voice` in the request wins outright (blends
  like `"af_heart,am_adam"` are still allowed and skip pairing); a profile's `pinned_base_voice`
  outranks the guess; nothing else does. Omitting `voice` is *not* a request for the default
  when a clone is in play, so an explicitly empty `voice` still 400s while the absent key does not.
- **The response says which was used.** `meta.clone.base_voice` is the voice actually rendered,
  `base_voice_source` is `"requested"` or `"paired"`, and `base_voice_pairing` is the full report
  with every candidate's `semitones_from_target` plus `base_f0_hz`, `converted_f0_hz` and
  `converter_offset_semitones`. A pairing that cannot be decided returns
  `base_voice: null` with a `reason` and the request falls back to `DEFAULT_BASE_VOICE`
  (`af_heart`) - the fallback is visible, never a surprise.
- **Pairing refuses to guess without a target.** No `median_f0_hz` on the profile means no
  ranking is possible, so `pair_base_voice` returns `base_voice: None` rather than a default.
- **`update_profile` validates every field before writing any of them.** Renaming a profile and
  pinning a base voice are one atomic `meta.json` swap (tmp + `os.replace`); half of one leaves
  a profile whose name and base voice disagree about when they were set, which makes a rollback
  ambiguous. A blend is refused as a pin: it has no pitch of its own.
- **Ranking by pitch deliberately disagrees with `identify`.** `/api/voices/identify` scores
  post-hoc timbre similarity and has better scores for worse-sounding voices; the pairing is
  chosen on the cost of fixing the voice instead.

### The converter's latent draw (`voice_clone.convert` → `POST /api/tts` `clone_seed`)
- **OpenVoice's `PosteriorEncoder.forward` samples its latent, not its mean:**
  `z = m + torch.randn_like(m) * tau * exp(logs)`. `voice_conversion` is called **once per
  sentence** (`/api/tts` loops sentences → `convert`), so with torch's global generator unseeded
  every sentence of one narration is re-timbred from a **different draw of the same
  distribution**. That is the sound of a narrator who cannot hold a voice.
- **`convert` forks the generator and seeds it**, so all sentences share one draw. The fork is
  what makes it safe: `/api/music` (MusicGen) draws from the same global generator in the same
  process, so seeding without forking would make this endpoint's internals other people's output.
  `seed=None` forks nothing and draws from the live generator - OpenVoice's own behaviour, kept as
  the escape hatch.
- **The report says whether it was pinned:** `meta.clone.seed` and `meta.clone.seeded`. A caller
  who hears instability needs to know whether the endpoint did it or they did.
- **A non-integral `clone_seed` is rejected, not truncated.** `int(1.5)` is 1: a typo answered
  with a confident wrong answer is worse than no answer.
- **How much this was worth, measured** (`seed_stability.py`, 4 renders of one 7-sentence
  paragraph, log-mel timbre vectors): mean cosine between sentences of a render **0.953**, the
  same sentence re-rendered **0.982**, across/within per-band sd ratio **0.43**. So the noise is
  real and reproducible, but it is roughly **10% of the within-render timbre spread**, not all of
  it. Fixing it makes narration deterministic and a little steadier. It is not a cure for "this
  clone sounds bad", and should not be sold as one.
- **Measured alongside, so the next person does not re-chase it** (librosa.yin, `pitch_diag.py`):
  a clone of this profile lands within **0.1 semitone** of the enrolled `median_f0_hz`, and a
  waveform autocorrelation over 20-500 ms finds **no reflection** (best lag r = 0.08-0.12, well
  under the band's own p99, and no better than plain Kokoro with no clone at all). "It sounds
  like there is an echo" is therefore not an echo in the narration: OpenVoice's decoder is a GAN
  vocoder and is characteristically a little ringy, and anything else is the music bed.

### Speaker identification (`voice_clone.py` → `POST /api/voices/identify`, `/calibrate`)
- Built on the artifact the system **already has**: cosine similarity of OpenVoice's 256-d
  reference encoder against each profile's centroid. Zero new models, zero new VRAM.
- **The threshold is derived, not chosen.** `identity_threshold(spreads) =
  clamp(1.5 * max(spread), 0.05, 0.95)` - `max` over the **worst** profile, not the average, so a
  consistent majority cannot talk the floor down and then reject their own re-records.
- `create_profile` stores `takes.pt` alongside `se.pt` and records `intraspeaker_spread` (pairwise
  over takes, or **within the take's windows** when there is only one). Reporting 0.0 there would
  claim a certainty we do not have.
- `identify` scores the **best single window**, not the mean (half a minute contains breaths and
  doors), and returns the ranking **even when nothing matches** - an agent needs to say
  "closest is X". 404 means "no voices enrolled", 422 means "not enough speech".
- **The `openvoice` package ships no `verifier/` subpackage**, so there is no WavLM verifier
  available. `identify` is the seam where one would drop in: it takes audio and returns a
  ranking, and knows nothing about how the scores are made.

### Raven / SharedLLM can drive all of it
`../SharedLLM` registers `sharedllm_podcast_render`, `sharedllm_speaker_identify` and
`sharedllm_list_voices` (`tool_registry.py`), routed to `EXECUTION_SVC`
(`/execute/podcast_render|identify|list_voices`) by `services/execution/handlers/podcast.py`,
which calls the dashboard at `ALPACA_WEB_URL` (rendering - the mixer lives there) and the audio
server at `ALPACA_AUDIO_URL` (identification - OpenVoice's reference encoder only exists in the
container that has torch). `tests/test_sharedllm_contract.py` pins alpaca's copy of the tool
vocabulary against SharedLLM's in **both** directions, so a tool added on either side without the
other fails the build.

### Vision benchmarks (`vision` group, `scripts/gen_vision_fixtures.py`)
- Eight drawn images with known answers (receipt total, device serial, table cell, which switch is
  on, a settings screen's battery level, a bar chart against gridlines, counting red circles among
  red squares, a grid cell). The generator draws them deterministically and writes them into
  `benchmark_tests.json` as `data_base64` attachments (`data/` is gitignored); edit the generator and
  re-run it with `--apply`, never the JSON. `test_the_shipped_vision_category_is_what_the_generator_draws`
  keeps the two in step. Answers are numeric or exact strings - a letter key would join the
  multiple-choice balance, and a word can pass by accident when a model lists every option.
- The runner sends image attachments as the proxy's Ollama `images` field. **A model without a
  projector is skipped, not failed**: llama-server rejects the image ("image input is not supported -
  ... mmproj"), the result carries `skipped: true`, it is left out of every score, and a group whose
  tests were all skipped emits no `category_` block at all. The direct path and online providers
  skip image tests too (no image transport there). `_get_test_benchmark_stats` ignores skipped runs.
- Dashboard: `👁 Run Vision` and `⚡ Quick Benchmark` run one group on the SELECTED models (unlike
  Run Frontier All, which selects every model: a vision run on a text model is a wasted model swap).
  Vision tests are `kind: "image"`, so the Test Browser shows each image; results show `Skipped`.
- The old `mm_image_light_switch` referred to an "attached" image it never had; it was removed and
  the switch panel is now a real vision test.

### Creative benchmark tests (all in `benchmark_tests.json`, all scored)
| Test | Category | Type | What the grader actually checks |
|---|---|---|---|
| `creative_svg_theme_pack` | creative | functional | A **seamless tile** (square viewBox with `width == height`, `fill="none"`, stroke widths 1-1.5, opacities 0.06-0.22, colours as `{{accent}}` placeholders, no glyphs) **and** a 6-`<symbol>` sprite sheet. `scripts/install_theme_pack.py` turns a passing answer into a Jarvis theme pack. |
| `creative_illuminated_manuscript_john1` | creative | ui | All 18 KJV verses present, a page-named container with **its own** border, a real inline `<svg>`, and a working page flip. See `manuscript_rubric.py`. |
| `composite_sprite_bgm_game` | gamedev_alt | composite | The 4-stage tool path: LLM authors → sd-server renders the sprite → audio-server renders the loop → `grade_code(ui=True)`. **The assembled HTML is written to `data/artifacts/`,** which is what makes it playable in the arcade. |
- **Why SVG and not diffusion:** every SD flyer preset's negative prompt bans "garbled text,
  distorted letters, bad typography", and the repo ships **zero font files**, so any `<text>` in a
  generated asset falls back to whatever the render host happens to have. Deterministic SVG is
  machine-checkable.
- **Diffusion is never asked to draw text.** The same reasoning applies to the manuscript.

### Family Games (`arcade/family.py`, `arcade/family_games/`)
- Hand-built, touch-first games for the Jarvis family hub, all on one shared kit
  (`family_games/_kit/kit.js` + `kit.css`: HUD, title/pause/game-over cards, DPR canvas,
  pointer input, WebAudio sfx, particles, the score bridge). A game's `game.html` carries a
  `<!-- @family-kit -->` marker; `family.build_html()` inlines the kit, so the served page
  has no network dependency.
- At arcade startup `family.sync()` installs/updates each one as `data/arcade/games/family-<name>/`.
  It replaces only `game.html` and the descriptive meta; **scores, ratings, bests and plays are
  never touched**, so a new version keeps its scoreboard. The arcade image COPYs `arcade/`, so
  a game change needs `sudo docker compose up -d --build alpaca-arcade`.
- Lifecycle in `data/arcade/family.json`: `testing` (new games; playable, votable, not on the
  board) → `published` ⇄ `unpublished`. `POST /api/admin/family/<slug>/state` needs
  `ARCADE_ADMIN_TOKEN` (503 naming the variable when unset). `GET /api/family/games` lists all
  with their state; **Jarvis** decides what each viewer sees (players: every published game,
  best rated first; the benchmark shelf shows a game only once it is published to the family).
- **Mobile games only.** `arcade/mobile.py` `contract_report()` is the one mobile contract (viewport,
  fills any screen, no fixed canvas, DPR, touch input, no page gestures, safe areas, pause when hidden,
  rAF loop, personal best, score bridge, no name prompt). A built-in game that fails it is not
  installed; a `mobilegames` benchmark game that fails it stays an ordinary arcade game with
  `mobile_contract_failures` in its meta; publishing re-checks and refuses (400) a failing page;
  `is_family()` requires `mobile_compatible: true`. The benchmark grader uses the same function.
- Boards are per collection: `?collection=family` on `/api/highscores`, `/api/players*`
  counts only published Family Games; the default `arcade` board excludes them.
- Ratings count each named voter once (latest vote wins), so the rating bar cannot be
  stuffed by one member.
- Score bridge: the game posts `{source:"arcade-game", type:"score", score, run_id}`; the play
  page (`ARCADE_BRIDGE`) turns it into a capture `slug:run_id`, and relays the parent's
  `{source:"arcade-host", type:"saved", rank}` back so the game card shows the rank.
- Phone check: `PLAYWRIGHT_MODULE=<node_modules>/playwright node scripts/family_games_check.mjs <name>`
  plays a game at iPhone 13 / SE / Pixel 7 / iPad sizes and fails on console errors, a missing
  bridge message or page overflow.

### Checkers (`arcade/checkers.py`, `arcade/family_games/checkers/`, `/api/checkers/*`)
- **The one game two people play against each other**, so it does not fit the party engine's phase
  machine; it is its own module with its own in-memory room store (4-char codes, two seats, a
  per-room secret, TTL/idle pruning) modelled on the party rooms. It ships as the built-in family
  game `family-checkers`; no SharedLLM change is needed - it appears on the shelf once published.
- **The server owns the board.** `arcade/checkers.py` is the single source of truth: English
  draughts rules (diagonal-forward men, captures compulsory and chained, a crowning jump ends the
  move, kings move both ways, no-piece/no-move loss, a 40-move and a threefold-repetition draw),
  a small iterative-deepening alpha-beta opponent, and the rooms. The page is a thin client that
  draws a snapshot and posts the path of a move; it can never fabricate one.
- **Routes** (`arcade/app.py`, after the family admin routes): `GET|POST /api/checkers/rooms`
  (list/create; `mode` `friend`|`quick`|`ai`, or `code` to join), `GET /api/checkers/rooms/<code>`,
  `GET .../join.svg` (the invite QR), and `POST .../{move,ai,reset,leave}`. Errors are 404 (no room),
  403 (not a player), 400 (illegal move / not your turn). Adding the computer mid-lobby (`.../ai`)
  seats `Alpaca AI` in the free seat; the person is always Red and moves first.
- **It reuses Parable Party rather than reimplementing it.** `checkers.py` imports `party` (by name,
  the same dual-mode seam `app.py` has) to share the friendly room words (`party.ROOM_WORDS`, so codes
  read `NOAH`/`LION` instead of random letters) and the one-way public id (`party.public_id`). The
  room payload also carries `invite_url` and `qr_url`, built from the party section's
  `_public_base_url()` and the party QR pattern (`GET .../join.svg`, segno, `no-store`), so a friend
  arrives by link or by scanning the lobby QR. `party.py` itself is untouched.
- **Player ids are secrets.** A snapshot carries `public_id` only (sha256 of the room secret), never
  the id; and `legal` (the moves on your turn) is filled **only** for the seat about to move, so a
  spectator or the other seat cannot read your options.
- **The computer answers inside the same request.** After a human move, `submit_move` runs
  `_maybe_ai_unlocked`, so a poll never waits on a background thread and the turn always returns to
  the person. `choose_move` is bounded by `AI_TIME_BUDGET` (1.6 s) with depth up to 6.
- The page is a single kit-built HTML (`arcade/family_games/checkers/game.html`) with a custom lobby
  overlay (friend / quick match / computer / join-by-code, the server's `invite_url` + a scannable
  `qr_url`), a canvas board with slide + capture-burst animation, and a score bridge on the result
  card (`captures × 50 + 300 win / 120 draw`). It passes `mobile.contract_report` by construction.
- Tests: `tests/test_checkers.py` (rules, AI, rooms, the HTTP surface, the Parable Party reuse, and
  that the shipped page passes the mobile contract).

### Jubilee! (`arcade/jubilee.py`, `arcade/family_games/jubilee/`, `templates/jubilee_tv.html`)
- The Bible-lands property game: classic rules, three rulesets, scribe AI, phones + a TV stage. The
  **Jubilee specials** (Nov 2026) came from studying the top-rated digital versions of the genre
  (Monopoly Plus / 2024, Business Tour, Monopoly GO, Madness): what reviewers praised was less waiting
  between turns, a catch-up mechanic, a "hot spot" space, alternative wins, a narrator, AI that values
  sets. Each is a room rule (`_build_rules`); Family Fun starts with the first three, Quick with
  Kingdom win, Classic with none unless the lobby turns them on (the lobby turns the first three on).
  - `sword_drill`: landing on SCRIPTURE opens a 15 s question **for every phone at once** (the
    `pending` kind `"drill"` blocks the turn; `room["drill"]` holds the answer and the scribes' planned
    answers and is **never** copied into a snapshot). Fastest right answer +$100, other right answers
    +$25, then the Scripture card is drawn. Questions are Parable Party's checked `QUICK_DRAW` +
    `LIGHTNING` banks (every answer cited), least recently used per room. It closes early once every
    *present* human has answered.
  - `feast`: Sabbath Rest offers a feast on one of your unmortgaged lands (`pending` `"feast"`); rent
    there doubles (`_rent_for` = `_base_rent` × 2) until the next feast moves it.
  - `jubilee_year`: every 7 full rounds (`_advance_turn`), Lev. 25: prisoners go free; the poorest
    household's mortgages are lifted and it gleans $150. (Lifting *everyone's* mortgages was rejected:
    mortgage-everything-then-wait is a money printer.)
  - `kingdom_win`: 3 whole colour groups win on the spot (`_maybe_finish`).
- **The Herald** (`_event`): big moments (kingdom, hotel, rent ≥ $300, bankrupt, feast, drill win,
  pot, three doubles, the Jubilee) go to `room["events"]` with `event_seq`; phones and the TV show each
  once as a banner, with a quip from `HERALD` drawn least-recently-said. **Reactions** (`/react`, eight
  emoji, rate-limited) float up every screen. **Awards** (`AWARDS`, from `room["stats"]`) close a match.
- **Stand-ins:** a person whose phone has been away `STAND_IN_SECONDS` has a scribe play *only the
  turn* (roll, buy, pay; never trade/build/unmortgage), and only while someone else or a TV is
  watching. A debt the stand-in cannot raise waits `STAND_IN_BANKRUPT_SECONDS` before bankruptcy.
- **Scribes value sets** (`_ai_trade_worth`): a street that completes the *other* side's group costs
  them ~2.5× its price, unless the deal crowns them too (then swaps go through); they offer swaps
  first, lift mortgages when comfortable, and leave the Dungeon early in the game but sit tight late.
- Rooms persist as JSON (`presence.save_rooms_once`), so every new room field must be
  JSON-serialisable with **string** dict keys (`test_a_room_with_every_new_rule_in_play_still_saves_as_json`).
- **Board layout (phone and TV) follows the classic board exactly**: each side faces out from the middle
  (bottom row upright, left column turned 90°, top row upside down, right column −90°), colour band on
  the inner edge with a black rule, name in capitals under it, picture in the middle (Parable = a big
  "?", like Chance), price at the outer edge; corners drawn on the diagonal (Collect $200 with the red
  arrow along the edge; the Dungeon cell in the inner part with JUST / VISITING on the outer lane), the
  red name plate corner to corner, Scripture's card space top-left and Parables' bottom-right. An
  "upright text everywhere" redesign was tried and rejected by the owner: do not turn the sides upright.
  Owners show as a tint plus a strip on the outer edge (never colour alone: the deed sheet names them);
  pieces stand on the colour band (phone) or the inner edge (TV). Interface icons are one inline-SVG set (`UI_ICONS`/`ui()`),
  not emoji. Dialog rules from the genre research: the deed highlights the rent charged now; Buy,
  Tribute, debt and the Dungeon show a context card above the buttons; bankruptcy is only offered when
  selling everything cannot cover the debt, and asks to confirm.
- The TV page is ES5 (no `=>`, `let`, template strings) and its `.foot` class is the page footer
  (hidden in play): give new elements their own class names.
- **Lobby (Nov 2026):** rulebook as a three-way switch with its description under it; house rules and specials
  fold behind "House rules & specials (N on)" so "Open a room" is on the first screen of every phone (open by
  default only on big screens). The overlay scrolls from the top: `align-items/justify-content: center` on a
  scrolling flex box pushed the logo out of reach on short phones; the card uses `margin: auto` instead.
  **The create route must forward every rule flag** (`JUBILEE_RULE_FLAGS` in `app.py`): it used to pass only
  the three house rules, so every room got its rulebook's defaults whatever the lobby showed
  (`test_every_rule_the_lobby_sends_reaches_the_room`). An invite link opened by a phone with no name asks for
  one first (code filled in) instead of joining as "Player".
- **The board starts zoomed in on every screen** (the owner's choice; `zoomv2` in localStorage remembers a
  "whole board" tap). Portrait tablets use the stacked phone layout (the side-by-side one is for landscape or
  ≥1100 px wide).
- **Android bars:** the Jarvis app runs the game edge to edge and passes the status/nav bar sizes as
  `?safe=top,right,bottom,left` (→ `--fk-safe-*`). Every overlay pads by them (lobby, sheets, auction, card,
  drill, Jubilee, end), the board is sized from `--jb-vh` (the screen less those bars), never raw `dvh`, and
  the top bar drops the logo below 520 px so the leave button stays on screen. Checked by driving every screen
  at 412×915 (39/48), 360×740 (24/48) and landscape (24,48,0,39) and failing anything under a bar.
- **Robustness:** `applyState` ignores a snapshot for any room but the current one (a poll in flight when
  the player left used to be drawn over the next room) and draws each part in its own try/catch, so one error
  cannot leave a board without its action bar. Phone script errors are posted to `/api/jubilee/client_error`
  and appear in `docker logs alpaca-arcade` as `[jubilee client error]`. Leaving clears the card reveal, any
  sheet and the action bar. A TV with no room, or whose room has ended, follows the newest live Jubilee room
  (`GET /api/jubilee/rooms?live=1`) instead of sitting on "Game over".
- Fixed with the specials: guests' phones stayed on the waiting room after the host started; the
  phone end card never appeared (`applyState` set `endedShown` before `showEnd` checked it); computer-only
  turns never checked the round limit. `tests/test_jubilee_features.py` covers the specials.

### Party games on the TV (`arcade/party.py`, `/tv`, SharedLLM `tv_stage`)
- **The TV runs the game's stage page; it is never sent audio or a picture of it.** `/tv/<CODE>`
  (`arcade/templates/party_tv.html`) is a hands-free big-screen view: it polls the room as the stage
  (`?stage=1`), shows the join QR (`/api/party/rooms/<code>/join.svg` → `/join/<code>`), and plays the
  Alpaca TTS announcer on the TV's speakers. Bare `/tv` follows whichever room is active. It is ES5 + XHR
  + flexbox on purpose: TV browsers are years behind phones.
- **Phones stay quiet while a stage is live.** The room reports `stage_connected` (a stage polled in the
  last `STAGE_PRESENCE_SECONDS`) and the phone game skips its own announcer, so there is no echo.
- **No device is ever named in this repo.** Discovery and display belong to SharedLLM's execution service
  (`services/execution/handlers/tv_stage.py`), which is on the host network with Home Assistant,
  pychromecast and the LG/Samsung clients; the arcade's bridge network cannot do mDNS/SSDP. The arcade
  relays `GET /api/party/tvs` and `POST /api/party/cast` through the **Jarvis gateway** (`JARVIS_GATEWAY_URL`,
  the same `/api/arcade/{tvs,cast}` routes the Jarvis app uses) or, on the same host, straight to execution
  (`EXECUTION_SVC_URL`). Both need `JARVIS_INTERNAL_SECRET` (SharedLLM's `INTERNAL_SECRET`, acting as the
  household). Execution's :8003 is not exposed to the LAN, which is why the gateway is preferred.
  Unconfigured, discovery says so instead of guessing.
- **A caller picks the screen and the room, never the URL.** The cast route always sends this arcade's own
  `/tv/<CODE>` at the address the phone used (`X-Forwarded-*` aware, `ARCADE_PUBLIC_URL` overrides).
- How each screen shows it (SharedLLM): Google Cast (Chromecast, Google/Android TV, Cast built-in) → the
  DashCast receiver navigated to the page; LG → its browser via `webostv.command`; Samsung → its browser via
  `samsungtvws` (the TV asks once to allow "Jarvis"); Android TV without Cast → an app link via
  `androidtv_remote`; **Roku has no web engine**, so the page is rendered in headless Chromium and sent as a
  live HLS stream (`stage_stream.py`) to Media Assistant. Every result says which method worked and whether
  the TV confirmed it.
- **A streamed stage is seconds behind, and only a streamed stage waits.** The stage page knows it is being
  rendered into video (headless Chromium) and polls with `&video=1`; while such a stage is live the room's
  `stage_delay_s` is `PARTY_STREAM_DELAY_S` (default 8) or the host's own tuning
  (`POST /api/party/rooms/<code>/stream_delay`). Each phase gets that much extra time, phones show "Get ready"
  until `phase_age_s` passes it, the stage's clock runs that far ahead, and the host's phone speaks and plays
  the music (a stream carries no sound). Rooms on a live-page TV have no delay at all.
- **Game-show music is composed once by MusicGen** (`arcade/party_music.py`): a theme sting, a winner fanfare and
  loopable beds for the lobby, writing, voting and reveal, each ≤30 s, seeded, crossfaded into a seamless loop
  and stored in `ARCADE_DIR/party_music/`. Missing cues are composed in a background thread at startup (a cue
  that is not ready is just silent); `POST /api/admin/party/music/regenerate` redoes them. It plays wherever the
  announcer plays, ducks under the announcer, and the host can turn it off per room.
- **Two voices, one pipeline** (`arcade/announcer.py`, `party.synthesize_show_line`). The announcer is the
  `bm_fable,bm_lewis,bm_george` blend at 1.08x (1.15 was too fast in play) with per-sentence pauses, chosen by ear over three audition
  rounds; its chain is deliberately clean (high-pass, presence, one compressor, no echo or drive), and everything but
  an exclamation sits `SHOUT_LIFT_DB` under it so the shouts land. `depop()` fades out the ~2 ms burst Kokoro puts at
  the start of a clip that opens on a vowel ("Ooh."), which was heard as a click after a pause. A line that opens with
  "Extra! Extra!" is split: a paper boy shouts "Extra! Extra! Read all about it!" first. No Kokoro voice is a boy
  (every male voice measured 88-166 Hz), so he is `am_eric,af_kore` (~170 Hz) resampled up 1.32x to ~235 Hz,
  band-limited, driven and given a street slap echo. Stdlib only, ~0.2 s a line, cached with the clips.
- **243 writing prompts in 9 round types, plus 275 race clues and boards** (`PROMPT_BANK` + `arcade/party_prompts.py`, validated by
  `tests/test_party_prompts.py`, including that every Truth or Bluff truth trips `_matches_truth` and its bluffs do
  not). A match is an easy Blank-O-Matic opener, five different round types drawn per match (always one Truth or
  Bluff), and the double-points Survey Says finale. Prompts are chosen least-recently-used across all rooms.
- **AI players only at a small table, and the trap is always there.** Scribes sit in only while 2 or fewer people play
  (to make three seats). With no AI players at all, the house plays a second Scribe's Trap drawn from the prompt's
  `bot_answers` (`opt_house_extra`, `_house_extra_answer`); both cost 250 x multiplier, like the first.
- **Pronunciation is measured, not guessed.** `announcer.PRONUNCIATIONS` holds misaki IPA (misaki's own symbols:
  `O A I ʤ`, never `oʊ eɪ aɪ dʒ`) for every Bible word misaki says wrong, checked in the audio-server container with
  `KPipeline(lang_code="a", model=False).g2p`; `SAID_RIGHT` lists the ones it already gets right. Possessives go
  inside the mark, "Job" is the man unless the words around it make it a task, and `unshout()` lower-cases words in
  capitals (headlines, "WE ASKED 100 PARENTS"), which misaki would otherwise spell letter by letter.
- **A changed music recipe recomposes itself.** Each cue's file has a `.json` sidecar with the prompt, seed and length
  it was made from; `party_music.is_current()` treats a mismatch like a missing file.
- **Beds loop on whole bars** (`audio_loops.loop_to_bars`, see below). MusicGen's own output is kept unlooped as
  `<cue>.raw.wav` (+ `.raw.json`), so a new `SHAPE_VERSION` re-renders the beds from it on the CPU. A bed composed
  before raw clips were kept has nothing to re-shape from: it keeps playing as it was and is listed in the manifest's
  `needs_regenerate` until an admin runs `POST /api/admin/party/music/regenerate` (the GPU is never taken for a
  shape change on its own; a changed prompt or seed still recomposes automatically).

### Seamless loops on whole bars (`audio_loops.py`)
- **A crossfade at an arbitrary length makes a click-free seam but the beat stumbles:** a 23.4 s clip at 122 bpm is
  48.8 beats, so each repeat lands ~80 ms off the grid. `loop_to_bars` estimates the tempo (onset-envelope
  autocorrelation for a coarse lag, then a vectorised grid search of period and phase over the whole clip), starts
  on the first beat, and cuts to whole 4-beat bars plus the crossfade tail, so after the equal-power fold the loop is
  exactly N bars.
- **Only a real beat is cut to bars:** autocorrelation peak/mean >= 3.5 AND onset std / clip RMS >= 0.1 (noise and
  tones scored 2.1-2.4 and 0.03, beat tracks 14-20 and 0.5, a MusicGen bed 5.0 and 0.18). Otherwise it only
  crossfades. A half- or double-tempo read still cuts on whole beats.
- **Loop exactly once:** store the clip unlooped and loop it when it is used. Looping at creation and again on load
  folds the tail twice and the loop is no longer whole bars.
- **Level by RMS, not peak** (`normalise_rms`), with a soft knee instead of clipping.
- `POST /api/music` takes `loop: true` (clips only, default off): the response is the bar-aligned loop and
  `meta` gains `loop`, `bpm`, `bars`, `loop_s` and `beat_confidence` (`bars`/`bpm` are null when there was no beat).
  `meta.duration_s` is then the loop's length, shorter than `requested_duration_s` by design.
- The podcast mixer's procedural bed needs none of this: it is synthesized to the episode's length (speech + 4 s),
  so it is never repeated, and its pulse is on an exact grid. Its **sting** path (a MusicGen clip used as the bed)
  is repeated by `loop_to_length` at an arbitrary length and can stumble the same way; not changed yet.
- **Race rounds** (`arcade/party_race.py`, content in `arcade/party_race_content.py`): Quick Draw (5 clues, 4 choices),
  Lightning (8 true/false), Pair Up (match 5 pairs) and In Order (sort 5). Everyone answers at once; the first correct
  answer scores most (1000/750/600...), a wrong tap in Quick Draw or Lightning costs points, and boards score per right
  part plus a speed bonus for a perfect board. The phase is `racing`; clues advance inside it (`step` in the snapshot
  changes per clue and per answer flash, so screens redraw and the announcer speaks), and a streamed TV's lag applies
  per clue (`phase_age_s` is per clue). Answers go to `POST /api/party/rooms/<code>/race` `{player_id, item, choice}`.
  Every match has one race round, sometimes two, in place of a writing round.
- **Reveal, then scoreboard.** The answers screen shows only the answers; at `scores_at_s` (5 s after the result is
  called, 8 s into a race reveal) the TV and phones switch to a full-screen scoreboard with "Up next", for about 8 s.
  The music sits well under the announcer: bed volumes 0.15-0.2 and ducked to 22% while a line plays.
- **The announcer's chain must never add a click.** `compress()` smooths its gain and looks ahead 5 ms (it used to
  clamp down inside a hard vowel onset after a pause, which was heard as a click), fades are S-curves, and
  `test_the_chain_adds_no_clicks` holds it. The remaining sharp edges in a line are Kokoro's own plosives.
- **Lines are timed, jokes fitted.** Every line the announcer says is measured from its audio (`_spoken_seconds`);
  a reveal's result-and-joke line is made in the background as the reveal starts, and the reveal is held exactly that
  long (the clip is then cached, so the TV speaks at once). Jokes are chosen at random, least recently told in any
  room first and never twice in a room, and a writing-phase joke is only one that ends before the ten-second call.
- **Emoji on TVs without an emoji font** (a 2020 LG drew boxes): the stage measures a smiley on a canvas and, if it
  has no colour, swaps every emoji for its Twemoji image in `arcade/static/twemoji/` (CC-BY 4.0; `?emoji=img` forces it).
- **The host never repeats himself in a room.** `_pick()` chooses each moment's line once, never one the room has
  heard until it has heard the whole list, least recently said anywhere first. Lists are the `HOST_*` pools plus
  `arcade/party_host_lines.py` (523 more: openers, round intros per kind, standings talk, race quips...).
  `standings_line()` comments on the scoreboard after a result (runaway, close, tied, comeback, last round).
  **No fixed sentence in a result.** The voted-round winner (`HOST_ROUND_WINNER`, with `{who}`/`{take}`/`{has}`/`{was}`),
  the truth found, the room trapped, the race winner/perfect/nobody and the lead-in to the between-rounds joke
  (`HOST_JOKE_LEADIN`, `HOST_THINK_LEADIN`), each race clue's answer (`HOST_FLASH_FIRST`/`_NOBODY`, salted per clue) and
  the race intro (`RACE_INTROS` + `ROUND_INTROS[kind]`) all go through `_pick()`; "A triumph of taste. Or at least, of
  votes." once closed every round and "got it first. Naturally." every clue. Lines in a pool should not share a
  sentence either (two "Ten seconds left." openings sound like a repeat): simulate a few matches and count sentences.
- **A race clue is closed while it is read.** `open_after()` holds answers until the TV has said the clue (its
  measured length, capped at 12 s); phones grey their buttons ("Listen to the question...") and every clue's line
  is made as the race starts so the TV speaks it at once.
- **The TV stage is a 16:9 board that fits any screen.** Every size in `party_tv.html` is in `rem`, and the page sets
  the root to a tenth of the largest 16:9 frame the screen holds (`sizeFrame`), so a 4:3 or portrait screen letterboxes
  instead of reflowing; `body` gets its own small size because the root is a layout unit, not a text size. A screen with
  more on it than fits is scaled down inside `.fitbox` (`fitMain`), never clipped. Write new sizes in `rem`
  (`1rem` = `10vh` on a 16:9 screen), never `vh`/`vw`, and no `inset` (Chrome < 87 on webOS ignores it).
- **Visual check:** a stand-in arcade on :5099 can stage every screen and photograph it at TV and phone sizes
  (see the session tooling pattern in `scripts/family_games_check.mjs`); long names, a long unbroken word and seven
  options are the cases that used to clip. Phones give names two lines and keep a round's change under the score.
- **Duplicate answers share one option** (`_build_voting_options_unlocked` merges by `_normalize_compare`; typing the
  trap's words counts as playing it). A player who leaves mid-race takes their taps with them, and a race's answer
  flash is held until its "X got it first" line has been said (`_hold_flash_for_the_line_unlocked`).
- **Every screen goes everywhere at once** (`_gate_unlocked`). A new screen (`step_key`: match:round:phase[:step])
  starts closed: every client gets `waiting` and no content (prompt, ballot, reveal, clue are withheld; answers,
  votes and race taps are refused). Each device reports it is on it (`?ready=<stepKey>` on its poll); a live TV
  reports it has the host's line in hand (`POST .../said {key, event: "ready"}`); with no TV the room makes the line
  itself first. When all are ready the screen goes `GO_LEAD_S` later (`go_in`), the TV starts its line then, and
  the phase clock starts from that moment (`_start_from_unlocked`). Clients poll at `poll_ms` (200 ms while
  waiting). With a TV, a race clue opens `OPEN_LEAD_S` after the TV reports `"end"` of reading it (every client is
  told `opens_in` in advance, so polling order gives nobody a head start) and an answer flash ends on its `"end"`.
  Nothing waits on a guessed time: a device or TV that stops polling (`PLAYER_AWAY_SECONDS`,
  `STAGE_PRESENCE_SECONDS`) is simply no longer waited for. A video stage keeps its own fixed delay and no gate.
  **While a screen waits, its round is paused** (`_check_auto_advance_unlocked` does nothing while `gated`): the
  first deploy let writing, voting and the reveal expire behind "Get ready". **Only devices that report are waited
  for** (`reports_ready`, set by any poll carrying `ready`, even empty): a page left open across a deploy never
  reported and froze the room, showing an empty answer box. Snapshots carry `build` (a hash of the screens' code);
  an open page that sees it change reloads itself. TV timers (reveal steps, chatter) also wait for the go.
  **Each round's opening line is made before the round starts** (`_prepare_round_unlocked`): during the previous
  reveal, and for round 1 while the room waits in the lobby (`prepared_schedule` and `prepared_match_id` are kept
  apart, since the opener is chosen per match and the match on screen still reads `schedule`). Without it the TV sat on
  "Get ready" ~15 s while the long opening (banter, story, prompt) was made. Race rounds premake their own lines.
  **The party game page is served `no-cache`** (`meta.party`), never `stale-while-revalidate`: a browser kept an old
  copy and needed a hard refresh. Single-player family games keep the fast cached launch.
  **Every screen counts down to the same server moment**: snapshots carry `server_time`, `deadline_at`, `go_at`
  and a race's `open_at`; each page keeps its offset from the poll with the shortest round trip (`noteClock`) and
  counts to `localAt(...)`. Counting from "seconds left" on arrival made a slow TV run a second or more behind. A race
  clue being read sends `listening` and its full `seconds`, held still on every screen until answers open.
  Gate events and TV reports are logged (`arcade.party`: "go ...", "tv ready/end ...") so a live game can be
  followed with `docker logs alpaca-arcade`.
  **Nothing waits on one message:** the stage snapshot says what the room still needs from the TV (`tv_needs`:
  "ready"/"end") and the TV re-sends it (and retries a failed POST), so a lost report cannot hold a screen or a
  locked round. Only a TV page that reports (`tv_reports`, set by `rtt` on its polls) sets the pace; an old page
  left open across a deploy is ignored. Writing/voting open on the TV's "end" of the question line (`open_at`,
  `listening`), race clues get their full `ITEM_SECONDS` from when they open, an answer flash stays at least
  `FLASH_MIN_S`, and the opening line is chosen on the word estimate so measuring its clip never changes it.
  Party tests count devices as ready via the `party_devices_ready` fixture; `party_gate` tests keep the gate.
  Measured in browsers: TV, phone and desktop showed a question within 70 ms of each other.
- **Taps belong to the screen they started on** (`freshTap` in the phone game): a finger that went down before the
  screen changed does not press the new button under it. The answer box is never rebuilt while focused, and Return
  closes the keyboard instead of sending (it sent half-written answers).
- **Only winning answers are signed at the reveal**; the rest stay anonymous (`is_mine` still tells a phone its own).
- **Every writing prompt's story is told first** (`party_story_context.STORY_CONTEXT`, by id, one or two sentences
  naming the chapter; `party_scripture.story_context` falls back to "This one comes from <book> chapter N." for an
  AI prompt). A Truth or Bluff story stops before the answer (tested with `_matches_truth`). The banter is dropped
  when the opening would pass `OPENING_LINE_MAX_S`, and the writing clock grants the reading time (up to
  `PROMPT_READ_MAX_S`). **The verse itself is shown, not read:** under the prompt while writing and voting (never in
  Truth or Bluff, where it is the answer), at the reveal, and under each race answer.
- **Ids on screens are public.** A player's own id authorises their actions, so snapshots carry
  `public_id(room, pid)` only and tell each phone which one is `you`. Host actions must name the host; `/next`
  carries the screen it was tapped on (`expect`) and is ignored if the room has already moved on.
- **Room snapshots never carry credentials.** An earlier version stored the HA URL + token on the room and
  serialized it to every phone; `test_room_snapshots_never_carry_tv_credentials` keeps it out.

### Error Types & Fixes
| Symptom | Cause | Fix |
|---------|-------|-----|
| `/slots` 400 Bad Request | Missing `?model=` param | Always pass `model` query param |
| `/slots` 400 with `--` in model ID | (Old bug - was fixed by passing full ID) | Use `backend_model` as-is with `--` |
| Proxy unreachable from telemetry | Proxy on `host` network, telemetry on compose | Add `extra_hosts` + `PROXY_URL=http://host.docker.internal:11434` |
| Stop marker blocks new pulls | Leftover `.alpaca-stop/{model}` file | Clean up on pull failure/completion |
| Browser shows stale search results | Cached `dashboard.js` | Add `Cache-Control: no-store` via `@app.after_request` |
| Benchmark returns empty for thinking models | Model outputs `<think>` block with no content | Add `"think": False` + `strip_thinking()` |
| Download hangs/stuck | `readline()` blocks forever | Use `select.select()` with 1s timeout |
| CLI games crash with EOFError in sandbox | `input()` gets no stdin | `run_code_once` redirects `/tmp/stdin.txt` for non-SQL langs |
| `outdated_only` runs ALL tests | Empty `test_ids` list is falsy at `if test_ids:` | Return `{"status":"No outdated benchmarks"}` early instead of falling through |
| `_outdated_test_ids` misses models | Sanitized filename vs public model name | Compare both `model` and `re.sub(r"[/:.]","_",model)` forms |
| Every "Apply to Profile" click is a no-op | The sanitiser stripped `-` and `_` but not `:`, so a public name never matched the router GGUF stem | Strip `:` and `.` too (web/app.py `apply_telemetry_recommendations`) |
| A near-blank page scores as a rendered UI | `_screenshot_has_content` only tested pixel variance, and anti-aliasing alone produces hundreds of greys | Ink-coverage floor, calibrated against the real screenshots in `docs/screenshots/` |
| A test can never pass | `num_predict: 0` survives `turn_budget`'s `max(0, …)` and reaches llama-server verbatim | `num_predict >= 1`, pinned per test by `test_benchmark_tests_schema.py` |
| A podcast bed is 30 s long | MusicGen's positional table is 1500 frames = 30.0 s; `min(duration_s*50, 1500)` clamps silently | Synthesize the bed procedurally; use MusicGen only for a short sting |
| The podcast bed drowns the speech | `_wav_bytes` peak-normalises before encoding | `podcast_mixer.encode_wav` never normalises |
| Voice ID rejects a speaker's own re-record | A hand-picked threshold | `identity_threshold()` derived from the worst profile's intra-speaker spread |
| A cloned voice sounds buzzy, "singing" or like it has an echo | A base voice far from the profile's `median_f0_hz` forces `correct_pitch` to phase-vocoder the whole render | Omit `voice` so the server pairs one within `PAIRING_MAX_SEMITONES`, or pin it on the profile |
| A narration changes voice from sentence to sentence | `voice_conversion` is called per sentence and samples its latent, so each sentence got a different draw | `convert` now seeds and forks the generator; `clone_seed: null` to opt out |
| `clone_seed: 1.5` is accepted and behaves like `1` | `int()` truncates | Reject non-integral values; a seed the caller did not mean is worse than no seed |
| A request 503s with `queue_timeout` right after a model swap | `/slots?model=X` (and `/health`/`/props?model=`) make the router AUTOLOAD X: a telemetry poll for the outgoing model reloaded it beside the incoming one, which OOM'd while loading; the proxy had called the load "successful" 0.2 s after spawn and waited 121 s on a dead model | Only poll model-scoped endpoints when `/models` says that model is `loaded` (`router_model_state`); the proxy waits for the load to settle (`await_load_settled`) and `wait_for_slot` reloads a dead model while the request stays queued (≤3 reloads, reload time not charged to `queue_timeout`) |
| Every swap logs "Crash detected ... exited while loading" and a VRAM step-down for the incoming model | The router's `unload` returns before the old instance has freed its VRAM; the new load OOM'd and was counted as the new model's crash | `wait_for_models_released` (router unloaded + VRAM back near idle, 30 s cap); an OOM after that cap is retried, not recorded. Clear polluted state with `POST /admin/models/reset-learned-state` |
| Sphinx: ruff reformatted 28 unrelated lines | `ruff check --fix .` on a whole source tree | Scope `--fix` to new files; check `git diff` immediately after |

## Testing
**4,143 tests, all green on a clean machine** (`EXIT=0`, zero FAILED/ERROR). `pytest` from the repo
root: `testpaths = ["tests"]`, `pythonpath = ["."]`, `asyncio_default_fixture_loop_scope = function`,
and **`addopts = "-q -m 'not live'"`** - the `live` marker is deselected by default, so a bare
`pytest` is hermetic and a missing service is never a failure.

### `tests/conftest.py` - what it guarantees
- `pytest_report_header` prints the **live target** (`ALPACA_BASE_URL` / `ALPACA_PROXY_URL`,
  default `localhost:5000` / `localhost:11434`) and a `missing_facilities()` line
  (node / numpy / docker / playwright / sibling SharedLLM checkout), so a skip is never mistaken
  for coverage.
- An autouse `no_network` fixture replaces `socket.socket` with a subclass whose `connect` /
  `connect_ex` raise `RuntimeError` naming the test. **Anything not marked `live` physically
  cannot open a socket.** That is why a mock that is accidentally not applied shows up as a
  loud error rather than a 30-second connect timeout.
- Markers registered in `pyproject.toml`: `live`, `needs_docker`, `needs_node`, `needs_gpu`,
  `needs_sibling_repo`, `slow`.

### Test-file map
| File | Covers |
|---|---|
| `test_proxy_unit.py` | Slot allocation, queueing, VRAM budgeting, MTP/OOM ladders, keep-alive, SD native params |
| `test_per_model_engine.py` | Engine resolution, proxy chat routing, cross-engine swap, merged listings with Prism down, VRAM file-size estimate |
| `test_puller_engine.py` | `--engine prism` import/reindex, main-router isolation, profile-only `engine` key |
| `test_llama_server_prism_packaging.py` | Pinned Prism Dockerfile, compose service/env/mounts/ports, additive gitignore and env example |
| `test_web_integration.py` | Dashboard REST surface, profiles, pull, arcade, sandbox proxy, vision |
| `test_web_audio_routes.py` | All 7 `/api/audio/*` bridge routes (upstream path/verb/timeout per route) |
| `test_web_sd_routes.py` | All 7 `/api/sd/*` routes + `/api/companions` + QR burn-in |
| `test_web_sandbox_routes.py` | `serve` / `serve_ui` / `stop_serve` / `ui/{status,exec,restart,screenshot}` |
| `test_web_misc_routes.py` | Routing matrix, request mutations, telemetry recommendations, model lifecycle, ratings, pulls |
| `test_arcade.py` | Arcade service, publish pipeline, scores, achievements |
| `test_audio_server_unit.py` | The 606-line TTS/music service: validation order, model eviction, clone path |
| `test_voice_clone.py` + `test_voice_clone_identity.py` | Voice-clone analysis; **speaker identification and calibration** |
| `test_voice_clone_pairing.py` | Base-voice pairing: the free band, the all-costly fallback, the F0 cache, pins |
| `test_voice_clone_seed.py` | The pinned latent draw: repeat calls, a narration being one voice, the RNG not leaking, the `seed=None` opt-out |
| `test_audio_server_speaker_id.py` | `POST /api/voices/identify` and `/calibrate` |
| `test_audio_loops.py` | Bar-exact loops: pulse tracks at several tempos and odd lengths, noise/tones left alone, loop-once, the seam, a 1 s timing guard |
| `test_podcast_mixer.py` + `test_podcast_routes.py` + `test_podcast_frontend.py` | Podcast Studio end to end |
| `test_telemetry_monitor_unit.py` / `test_analyzer_unit.py` / `test_imageops_unit.py` | The daemons and the deterministic image editor |
| `test_dashboard_frontend.py` / `test_podcast_frontend.py` | `dashboard.js` via the **node-slice** technique |
| `test_benchmark_tests_schema.py` | All 307 tests + `_compute_test_hash` semantics + the answer-key balance |
| `test_manuscript_rubric.py` / `test_screenshot_ink_coverage.py` | The illuminated-manuscript rubric; the blank-page gate |
| `test_composite_sprite_game.py` | The `composite` tool-test path end to end, through the real publisher |
| `test_svg_theme_pack_grader.py` / `test_install_theme_pack.py` | The SVG theme-pack grader and its installer |
| `test_sharedllm_contract.py` | alpaca's `_CANONICAL_TOOLS` vs SharedLLM's `ALLOWED_TOOLS` (both directions) |
| `test_scripts_entrypoints.py` | Every `scripts/` entry point imports; `rebalance_choice_keys` / `gen_reasoning_estimates` are idempotent |
| `test_cli_verifier_unit.py` | `tests/test-alpaca.py` (its hyphen filename means pytest never collects it) |
| `test_ui_bugfix_regressions.py` | The four dashboard bugs, so they stay fixed |
| `test_live_services.py`, `test_dashboard_e2e.py`, `test_smoke_playwright.py` | `live`-marked only; need a running stack |

### Running them
```bash
pytest                     # the hermetic suite (live deselected)
pytest -m live             # needs a running stack; see .github/workflows/live.yml
pytest -k podcast -q       # one area
```
CI (`.github/workflows/test.yml`) runs `pip install -r requirements-dev.txt` + mypy, `ruff check .`,
`pytest -m "not live"`, and **mypy as a real gate** on the three files below. It used to run 2 of
21 files (12.5% of the suite).

**Long runs:** a full `pytest` takes ~100 s, which exceeds a 120 s tool timeout, so background it
(`nohup bash -c '… & disown'`) and poll the log. Note that with `-q` the summary line is **not
always emitted** - assert on the exit code plus a zero `grep -cE "^FAILED|^ERROR"` count, never on
the absence of a "passed" line.

## Linting & Type Checking
```bash
# Ruff linting (scope --fix to NEW files: a whole-file --fix also repairs unrelated debt)
ruff check .

# mypy (selective strict mode) - these three are the CI gate
mypy web/app.py llm_benchmark_suite.py   # strict (disallow_untyped_defs = True)
mypy web/shared_llm_benchmark.py         # lenient (web.* exempt)
```
`mypy.ini` pins `python_version = 3.12` - modern numpy ships `type X = ...` stubs, and on 3.10
mypy aborts before checking anything. Ruff's `RUF001/002/003` are per-file-ignored for
`tts_text.py` and `manuscript_rubric.py`: the en-dash scripture ranges, IPA stress marks and curly
quotes are those modules' **input domain**, and ASCII-folding them breaks the tests.

## Common Workflows

### Rebuild & Restart Services (Use `sudo` for full model directory & docker socket access)
```bash
sudo docker compose up -d --build alpaca-web       # rebuild web
sudo docker compose up -d --build alpaca-telemetry # rebuild telemetry
sudo docker compose up -d --build alpaca-proxy     # rebuild proxy
sudo docker compose up -d                          # all services
```

### Safe Restart (never kills a running benchmark)
Direct `docker compose restart` kills any active benchmark run. After `git pull`,
use the idle watcher instead - it polls `/api/status` and restarts only when idle:
```bash
./scripts/restart-when-idle.sh [service] [max_wait_s] [poll_s]
# e.g. nohup ./scripts/restart-when-idle.sh alpaca-web > .tmp/restart-when-idle.log 2>&1 &
```
Defaults: `alpaca-web`, 24h max wait, 60s poll. Logs to `.tmp/restart-when-idle.log`.
Pure bind-mounted Python changes (e.g. `web/`, `llm_benchmark_suite.py`,
`online_providers.py`) need only a restart, not a rebuild.

### View Logs
```bash
sudo docker compose logs -f alpaca-web
sudo docker compose logs -f alpaca-telemetry
sudo docker compose logs -f alpaca-proxy
sudo docker compose logs -f llama-server
sudo docker compose logs -f sd-server
```

### Clean Stop Markers (if stuck)
```bash
rm -f .alpaca-router/.alpaca-stop/*
```

### Run Benchmarks Manually
```bash
# Direct llama.cpp benchmark
python llm_benchmark_suite.py

# SharedLLM benchmark (via proxy)
# Accessed via web dashboard UI or programmatic call to /api/run/shared_llm
```

### Model Pull from CLI
```bash
python alpaca-puller.py pull qwen3.6-35b-a3b:q4_k_m
python alpaca-puller.py pull username/repo.gguf --source huggingface
python alpaca-puller.py pull model --no-resume   # fresh download
python alpaca-puller.py import /models/partials/model.gguf --name model:q4_k_m --engine prism
python alpaca-puller.py import /models/partials/model.gguf --name model:q4_k_m --engine vision
python alpaca-puller.py reindex   # rebuild main router symlinks
python alpaca-puller.py reindex --engine prism   # rebuild Prism router symlinks only
python alpaca-puller.py reindex --engine vision   # rebuild vision router symlinks only
python alpaca-puller.py migrate model_name --to vision   # move an existing model to the vision engine
python alpaca-puller.py remove model_name
```

## Naming Conventions
- Model names: `family:quantization` (e.g., `qwen3.6-35b-a3b:q4_k_m`)
- Router symlink names: `{family}--{quantization}.gguf` (e.g., `qwen3.6-35b-a3b--q4_k_m.gguf`)
- Sanitized names (for filenames/markers): replace `/`, `:`, `.` with `_` → `qwen3.6-35b-a3b_q4_k_m`
- Router model ID: `family--quantization` (double `--` as separator)

## Environment Notes
- Python version: 3.11 (container), 3.14+ (host)
- GPU: NVIDIA (NVIDIA Container Toolkit, CUDA 12)
- Ollama models stored at `/usr/share/ollama/.ollama/models` (host) → `/models` (container)
- Router symlinks at `.alpaca-router/` (local) → `/router-models` (container)
- Data directory: `./data/` (telemetry logs, benchmark results)
- Slots cache: `.slots-cache/`

## Debug Tips
1. **Search returns 0 results**: API works (curl test), browser has stale `dashboard.js` - hard-refresh or check cache headers
2. **Pull fails with "Interrupted"**: Check for leftover `.alpaca-stop/{model}` marker files
3. **400 on `/slots`**: Always pass `?model=` parameter, use full backend_model ID with `--`
4. **Telemetry container can't reach proxy**: Proxy is on `host` network; use `host.docker.internal:11434`
5. **Benchmark empty results for thinking models**: Ensure `"think": False` and `strip_thinking()` applied
6. **Download stuck**: Check if `select.select()` timeout is working, verify `_terminate_process()` is called on cancel
7. **Model not appearing in list**: Run `python alpaca-puller.py reindex` to rebuild router symlinks
