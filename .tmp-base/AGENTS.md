# AGENTS.md - Alpaca LLM Benchmark Suite

## Project Overview
Alpaca is an LLM model management, benchmarking, and telemetry dashboard for local GPU deployments. It provides:
- **Model pull/download** from Ollama Registry and Hugging Face GGUF repos
- **Router-based model management** with automatic hot-swap between models
- **Functional and performance benchmarking** across the general suite, SharedLLM tasks, and a multi-turn agentic workflow
- **Real-time telemetry** (VRAM, RAM, context usage) with self-healing triggers
- **Image generation** (stable-diffusion.cpp) with deterministic text composition
- **Audio**: Kokoro TTS, Piper, OpenVoice V2 voice cloning, speaker identification, and a procedural podcast mixer
- **Web dashboard** with SocketIO for live status updates, an arcade, and a sandbox

## Architecture and Services (Docker Compose)

| Service | Image | Role | Network | Port |
|---------|-------|------|---------|------|
| `llama-server` | `Dockerfile.llama-server` (llama.cpp CUDA) | Main GPU inference server | Compose | 8080 |
| `llama-server-prism` | `Dockerfile.llama-server-prism` (Prism ML llama.cpp CUDA) | Additive GPU engine for models marked `engine = prism` | Compose | 8082 internal, `127.0.0.1:8083` host |
| `llama-server-vision` | `Dockerfile.llama-server` | Additive engine for `engine = vision`; GPU peer when free, CPU fallback when busy | Compose | `127.0.0.1:8084` host |
| `sd-server` | `Dockerfile.sd-server` (stable-diffusion.cpp CUDA) | Image generation | Compose | 8081 |
| `audio-server` | `Dockerfile.audio` (pytorch CUDA) | TTS, music, voice cloning, speaker ID | Compose | 8082 |
| `alpaca-proxy` | `Dockerfile.proxy` (FastAPI/Uvicorn) | Model router, proxy, slot management | **host** | 11434 |
| `alpaca-web` | `Dockerfile.web` (Flask/SocketIO) | Dashboard, benchmark runner, podcast mixing | Compose | 5000 |
| `alpaca-telemetry` | `Dockerfile.proxy` (async daemon) | Polls metrics, writes telemetry logs | Compose | - |
| `alpaca-curator` | `Dockerfile.curator` (FastAPI/Uvicorn) | Model curator: route catalog, probe health, curated selections, supervised jobs, and `POST /api/jobs` to run a brief on free models ([docs/MODEL_CURATOR.md](docs/MODEL_CURATOR.md)); the dashboard's Curator tab relays its reads | Compose | `127.0.0.1:11436` host |
| `alpaca-indexer` | `Dockerfile.proxy` (one-shot) | Model reindexing at startup | Compose | - |
| `whisper` | `rhasspy/wyoming-whisper` (CPU) | Speech-to-text for Jarvis voice | Compose | 10300 |

**Rebuild vs restart:** `curator/` (bind-mounted into `alpaca-curator`), `web/`, `llm_benchmark_suite.py`, `online_providers.py`, `analyzer.py`, `sandbox_exec.py`, `benchmark_tests.json`, `manuscript_rubric.py`, `alpaca-puller.py`, `data/` are bind-mounted (restart only). `alpaca-proxy.py`, `audio_server.py`, `tts_text.py`, `voice_clone.py`, `audio_loops.py` are COPYed into images and need `sudo docker compose up -d --build <service>` (`audio_loops.py` is also in `alpaca-arcade`).

**Time zone:** containers default to UTC; set `TZ=` in `.env` to host zone. Changing TZ requires recreating containers (`docker compose up -d`), not restart; recreating `alpaca-web` kills a running benchmark, so wait until idle.

### Key Environment Variables
- `MODELS_DIR`, `ROUTER_MODELS_DIR` - model and router paths (`/models`, `.alpaca-router` in containers)
- `LLAMA_SERVER_URL`, `PRISM_LLAMA_SERVER_URL`, `VISION_LLAMA_SERVER_URL`, `AUDIO_SERVER_URL`, `PROXY_URL`
- `LLAMA_DOCKER_CONTAINER`, `PRISM_LLAMA_DOCKER_CONTAINER`, `VISION_LLAMA_DOCKER_CONTAINER`
- `VISION_GPU_MODE` (`auto`|`cpu`|`gpu`), `VISION_CPU_BUSY_PERCENT`, `VISION_CPU_BUSY_WINDOW_S`, `VISION_THREADS`
- `TELEMETRY_DIR`, `SLOTS_CACHE_DIR`, `VISION_SLOTS_CACHE_DIR`, `PRISM_SLOTS_CACHE_DIR`
- `OLLAMA_REGISTRY`, `HUGGING_FACE_TOKEN`, `DOCKER_SOCK`

### Cross-Service Communication
- `llama-server` exposes `/props`, `/slots`, `/completion`, `/embeddings`.
- `alpaca-proxy` fronts llama-server: `/api/tags`, `/api/chat`, `/admin/runtime`, `/admin/slots`, slot caching, model expiry. `POST /admin/restart` restarts llama-server.
- `audio-server` provides `/api/tts`, `/api/music`, `/api/voices*`, `/api/voices/identify`, `/calibrate`.
- `alpaca-web` talks to proxy + llama-server, bridges `/api/audio/*`, and hosts podcast mixer.
- `alpaca-telemetry` polls proxy runtime + llama-server props/slots, writes `data/telemetry/{model}.jsonl`.
- **Network topology:** `alpaca-proxy` is on `host` network; others are on compose network. Telemetry reaches proxy via `extra_hosts` + `PROXY_URL=http://host.docker.internal:11434`.

## Key Files and Responsibilities

| File | Role |
|------|------|
| `alpaca-puller.py` | Pull/import models (Ollama/HF GGUF), per-engine reindex, `migrate <model> --to <engine>` |
| `alpaca-proxy.py` | FastAPI router/proxy: model switching, slot allocation, KV cache checkpoints, engine routing |
| `llm_benchmark_suite.py` | `LLMModelBenchmark` - direct llama.cpp functional + performance benchmarks |
| `online_providers.py` | Online model adapter (OpenRouter, Hugging Face, Cloudflare, OpenCode Zen, CLIs) |
| `audio_server.py` | TTS (Kokoro/Piper), music (MusicGen), OpenVoice cloning, speaker ID |
| `voice_clone.py` | OpenVoice V2 cloning, enrolment quality, cosine speaker ID |
| `tts_text.py` | Pure text normalisation for TTS |
| `multistep_benchmark.py` | Multi-turn harness (4 fixed turns + one healing pass) |
| `context_awareness.py` | Resolves live `n_ctx`, clamps `num_predict`; raises rather than guessing |
| `sandbox_exec.py` | Docker sandbox: lint, execute, screenshot, serve, noVNC, CLI fixtures |
| `settings_scan.py` | Resource-guided llama.cpp settings search with thermal guards |
| `telemetry_monitor.py` | Async telemetry daemon writing per-model `.jsonl` |
| `benchmark_tests.json` | General suite test data |
| `web/app.py` | Flask dashboard backend + SocketIO + benchmark runner |
| `web/podcast_mixer.py` | Podcast mixing (numpy only) |
| `web/shared_llm_benchmark.py` | SharedLLM benchmark logic |
| `web/arcade_publish.py` | Publishes benchmark games into arcade service |
| `web/templates/index.html` | Single-page dashboard |
| `web/static/js/dashboard.js` | Dashboard frontend logic |

## Essential Operational Gotchas

- **Never restart during a running benchmark.** Direct `docker compose restart` kills active runs. Use `./scripts/restart-when-idle.sh [service] [max_wait_s] [poll_s]` (defaults: `alpaca-web`, 24h, 60s) which polls `/api/status` and restarts only when idle.
- **Single-file bind mounts go stale on `git pull`.** `alpaca-puller.py` and other top-level bind-mounted files keep the old inode in the container until restart. After pulling, restart bind-mounted services before using changed files; directory mounts (`web/`, `data/`) are not affected.
- **GPU placement is the model's own (vision excepted).** Only vision models may move between CPU and GPU at runtime (`VISION_GPU_MODE`). For other models the persisted preset (`n-gpu-layers`, KV/cache/ctx/flash-attn) is authoritative; CPU-configured models are never raised to GPU layers. VRAM estimates are vision-only/advisory. See [docs/engines_and_proxy.md](docs/engines_and_proxy.md).
- **Per-model engines are additive and opt-in.** `engine` in `<section>.profile.json` selects `prism` or `vision`; absent means `main`. `engine` is a harness key, never written to `models.ini`. One GPU holds one model; GPU engines swap with release waits. See [docs/engines_and_proxy.md](docs/engines_and_proxy.md).
- **No em/en dashes or banned AI-ism chars.** Do not write em dash, en dash, curly quotes, ellipsis, Unicode arrows, bullet/middle dot, or invisible chars in code, docs, comments, tests, or commit messages. Use plain ASCII (`-`, `'`, `"`, `...`, `->`). Run `scripts/check_no_dashes.sh`.
- **Plain commit messages.** No Co-Authored-By, no "Generated with", no attribution.
- **Delete models through the API, never by hand.** Dashboard `POST /api/models/delete` -> proxy `/admin/models/delete` handles unload, manifest/blob cleanup, router/profile/ini cleanup, reload.
- **Reindex inside the container, never on the host.** Router links are relative to container layout; host-side reindex can corrupt models.ini.
- **A running settings scan owns `models.ini`.** It holds `.alpaca-router/.settings-scan.lock`; delete/update operations must respect it.
- **Pulls run as subprocesses.** Stop markers live in `.alpaca-stop/{sanitized_model_name}`; clean them up on failure/completion. Download resume uses HTTP Range; `--no-resume` forces fresh download.
- **Router model IDs use `--`.** Full backend model ID (e.g. `qwen3.6-35b-a3b--q4_k_m`) must be passed to `/slots?model=...`; never strip `--`. llama-server `/slots` requires `?model=`.
- **Telemetry appends are unbuffered and self-repairing.** Bad lines are skipped; rotation/retention are bounded by age and size. Housekeeping must never cost a data point.
- **Browser caching:** Flask must serve `Cache-Control: no-store` for `.js`/`.css`.
- **Thinking models:** set `"think": False` in request payload and strip `<think>...</think>` blocks (`strip_thinking()`).
- **Sandbox stdin:** CLI games calling `input()` get scripted `/tmp/stdin.txt` redirect in `run_code_once`.
- **Companions are shared by filename** in `.alpaca-router/companions/`; a same-named companion of different size must be pulled with `--name <distinct-file>`.
- **Telemetry "Apply to Profile" no-op:** if the sanitizer stripped `:` and `.` the public name never matched the router GGUF stem; strip `:`, `.`, `-`, `_` consistently (`web/app.py` `apply_telemetry_recommendations`).
- **Ruff `--fix` scope:** a whole-tree `--fix` can reformat unrelated files; scope `--fix` to new files and check `git diff` immediately after.

## Testing, Linting, Type Checking, UI Harness

```bash
# Hermetic test suite (live deselected by default; addopts = -q -m 'not live')
pytest

# Live tests (require running stack and/or browser deps)
pytest -m live -rs

# Lint (scope --fix to NEW files; avoid whole-tree --fix)
ruff check .

# Mypy (CI gates these three)
mypy web/app.py llm_benchmark_suite.py
mypy web/shared_llm_benchmark.py

# Dash/AI-ism checker (tracked code extensions)
bash scripts/check_no_dashes.sh

# UI harness / browser smoke (live, needs Playwright Chromium + running dashboard)
pip install playwright requests
python -m playwright install --with-deps chromium
ALPACA_BASE_URL=http://localhost:5000 ALPACA_PROXY_URL=http://localhost:11434 pytest -m live -rs

# Family games mobile check
PLAYWRIGHT_MODULE=/path/to/node_modules/playwright node scripts/family_games_check.mjs <name>
```

Notes:
- `tests/conftest.py` enforces hermetic defaults: `live` deselected, and non-live tests cannot open sockets.
- A full `pytest` can take ~100s; when running with time limits, background it and check exit code + zero `FAILED|ERROR`.
- `mypy.ini` pins `python_version = 3.12`. Ruff `RUF001/002/003` are per-file-ignored for `tts_text.py` and `manuscript_rubric.py`.

## Common Workflows

```bash
# Safe restart after git pull (never kills a running benchmark)
./scripts/restart-when-idle.sh [service] [max_wait_s] [poll_s]

# Rebuild services (use sudo where needed)
sudo docker compose up -d --build alpaca-web
sudo docker compose up -d --build alpaca-telemetry
sudo docker compose up -d --build alpaca-proxy
sudo docker compose up -d

# Logs
sudo docker compose logs -f alpaca-web
sudo docker compose logs -f alpaca-telemetry
sudo docker compose logs -f alpaca-proxy
sudo docker compose logs -f llama-server

# Clean stuck stop markers
rm -f .alpaca-router/.alpaca-stop/*

# Model pull/import/reindex
python alpaca-puller.py pull qwen3.6-35b-a3b:q4_k_m
python alpaca-puller.py pull username/repo.gguf --source huggingface
python alpaca-puller.py import /models/partials/model.gguf --name model:q4_k_m --engine prism
python alpaca-puller.py reindex
python alpaca-puller.py reindex --engine prism
python alpaca-puller.py migrate model_name --to vision
```

## Naming Conventions
- Model names: `family:quantization` (e.g. `qwen3.6-35b-a3b:q4_k_m`)
- Router symlink names: `{family}--{quantization}.gguf`
- Sanitized names (filenames/markers): replace `/`, `:`, `.` with `_`
- Router model ID: `family--quantization` (double `--` separator)

## Environment Notes
- Python: 3.11 (containers), 3.14+ (host)
- GPU: NVIDIA (CUDA 12, NVIDIA Container Toolkit)
- Host models: `/usr/share/ollama/.ollama/models` -> container `/models`
- Router symlinks: `.alpaca-router/` -> `/router-models`
- Data: `./data/` (telemetry, benchmark results); slot cache: `.slots-cache/`

## Documentation Index

| Document | Contents |
|----------|----------|
| [docs/engines_and_proxy.md](docs/engines_and_proxy.md) | Per-model engines (main/prism/vision), VRAM swap/release, GPU placement, prompt keeper, voice pre-emption, llama.cpp preset keys, tuned profiles |
| [docs/benchmarks.md](docs/benchmarks.md) | Benchmark suite, Quick Benchmark, reasoning/thinking behavior, keyed grading, grader versioning, vision benchmarks, creative tests, benchmark gotchas |
| [docs/audio_voice_studio.md](docs/audio_voice_studio.md) | Podcast Studio, Piper voices, OpenVoice base-voice pairing, latent-draw seeding, speaker identification, Raven/SharedLLM audio tools, seamless loops, audio gotchas |
| [docs/image_studio.md](docs/image_studio.md) | Image Studio / stable-diffusion.cpp prompt block, capabilities, seed/reuse/refine behavior |
| [docs/video_studio.md](docs/video_studio.md) | Video Studio: AI motion stitching, reference images, keyframe animations, GIF output, reference audio, GPU arbitration |
| [docs/family_games.md](docs/family_games.md) | Family Games hub, Checkers, Jubilee!, Party games/TV stage, gate/sync rules, mobile contract, robustness details |
| [docs/whats_new.md](docs/whats_new.md) | Optional "What's New" dashboard tab: sections, env kill switch, cache/refresh, removal hooks |
| [docs/WAKE_WORD_TRAINING.md](docs/WAKE_WORD_TRAINING.md) | Household "Hey Jarvis" wake word pipeline: TTS positives, child shifts, family import, negatives, features, guarded MixedNet training, evaluation, HomeHub packaging |

## Mandatory UI Viewport & Responsive Gate
- Every change to `web/templates/` or `web/static/` MUST be verified across **desktop (`1440x900`)**, **tablet (`820x1180`)**, and **mobile (`390x844`)** viewports using Playwright before committing:
  - `document.documentElement.scrollWidth <= window.innerWidth` (`0` overflowing elements).
  - Visual screenshot inspection confirming clean spacing, readable typography, no overlapping controls, and `>= 44px` touch targets on mobile.
