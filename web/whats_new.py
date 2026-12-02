"""Optional "What's New" plugin module for the Alpaca dashboard.

Surfaces three compact sections in a single self-contained tab:

1. The latest benchmark run summary (newest runs, top models, score deltas).
2. New models across configured providers plus newly pulled local models.
3. Hugging Face GGUF repos that plausibly fit the local hardware.

All remote data is cached to ``data/whats_new/cache.json`` and refreshed in a
background thread on a six hour TTL, or on demand via the refresh endpoint.
Failures are recorded per source and never raised to the caller.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
from flask import Blueprint, jsonify

whats_new_bp = Blueprint("whats_new_bp", __name__)

ENABLED_ENV = "ALPACA_WHATS_NEW_ENABLED"
DEFAULT_ENABLED = True
REFRESH_INTERVAL_SECONDS = 6 * 60 * 60
CACHE_FILENAME = "cache.json"
DEFAULT_VRAM_GB = 24.0
DEFAULT_RAM_GB = 32.0
QUANT_NAME = "Q4_K_M"
PARAM_TO_GB = 0.6
HF_LIMIT = 100
HF_RECENT_DAYS = 60
HF_CANDIDATE_LIMIT = 25
HF_TOP_COUNT = 15
NEW_MODEL_LIMIT = 30
BENCH_TOP_MODELS = 3
SNIPPET_MAX_CHARS = 160

_refresh_lock = threading.Lock()
_refresh_in_flight = False


def whats_new_enabled() -> bool:
    """Read the plugin kill switch. ``ALPACA_WHATS_NEW_ENABLED=0`` disables it."""
    raw = os.environ.get(ENABLED_ENV)
    if raw is None:
        return DEFAULT_ENABLED
    return str(raw).strip().lower() not in ("0", "false", "no", "off")


def _cache_path() -> Path:
    return Path(os.environ.get("ALPACA_WHATS_NEW_CACHE_DIR") or (Path("data") / "whats_new")) / CACHE_FILENAME


def _read_cache() -> dict[str, Any] | None:
    """Return the cached snapshot, or None when missing or unreadable."""
    try:
        with open(_cache_path(), encoding="utf-8") as handle:
            data = json.load(handle)
        if isinstance(data, dict):
            return data
    except Exception:
        return None
    return None


def _write_cache(data: dict[str, Any]) -> None:
    """Persist the snapshot. Never raises: a read-only FS must not break the tab."""
    try:
        _cache_path().parent.mkdir(parents=True, exist_ok=True)
        with open(_cache_path(), "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2)
    except Exception:
        pass


def _now_iso() -> str:
    return datetime.now().isoformat()


def _cache_is_stale() -> bool:
    data = _read_cache()
    if not data:
        return True
    generated_at = str(data.get("generated_at") or "")
    if not generated_at:
        return True
    try:
        age = (datetime.now() - datetime.fromisoformat(generated_at)).total_seconds()
    except Exception:
        return True
    return age > REFRESH_INTERVAL_SECONDS


def _refresh_running() -> bool:
    with _refresh_lock:
        return _refresh_in_flight


def _start_refresh() -> bool:
    """Start a background refresh unless one is already running. True when started."""
    global _refresh_in_flight
    with _refresh_lock:
        if _refresh_in_flight:
            return False
        _refresh_in_flight = True
    worker = threading.Thread(target=_refresh_worker, daemon=True)
    worker.start()
    return True


def _refresh_worker() -> None:
    global _refresh_in_flight
    try:
        _refresh_once()
    finally:
        with _refresh_lock:
            _refresh_in_flight = False


def _refresh_once() -> dict[str, Any]:
    """Build a fresh snapshot, persist it, and never raise out to the caller."""
    previous = _read_cache() or {}
    previous_seen = _previous_seen_map(previous)
    errors: dict[str, str] = {}

    benchmarks_section = _build_benchmarks_section()
    if benchmarks_section.get("error"):
        errors["benchmarks"] = str(benchmarks_section.get("error"))

    new_models, provider_errors = _build_provider_models(previous_seen)
    errors.update(provider_errors)

    hf_section = _build_hf_section()
    if hf_section.get("error"):
        errors["huggingface"] = str(hf_section.get("error"))

    snapshot: dict[str, Any] = {
        "generated_at": _now_iso(),
        "benchmarks": benchmarks_section,
        "provider_models": {"new": new_models, "seen": previous_seen},
        "hf_models": hf_section,
        "errors": errors,
    }
    _write_cache(snapshot)
    return snapshot


def _previous_seen_map(cache: dict[str, Any]) -> dict[str, str]:
    """Map model id -> first seen timestamp from the prior cache snapshot."""
    provider_models = cache.get("provider_models")
    raw_new: list[Any] = []
    if isinstance(provider_models, dict):
        candidate = provider_models.get("new")
        if isinstance(candidate, list):
            raw_new = candidate
    seen: dict[str, str] = {}
    for entry in raw_new:
        if not isinstance(entry, dict):
            continue
        model_id = str(entry.get("id") or "")
        first_seen = str(entry.get("first_seen_at") or "")
        if model_id and first_seen:
            seen[model_id] = first_seen
    return seen


def _snippet(text: str, max_chars: int = SNIPPET_MAX_CHARS) -> str:
    clean = " ".join(str(text or "").split())
    if len(clean) > max_chars:
        return clean[:max_chars].rstrip() + "..."
    return clean


# ---------------------------------------------------------------------------
# Section 1: latest benchmark summary
# ---------------------------------------------------------------------------


def _benchmark_instances() -> tuple[Any, Any, Any]:
    from web.app import benchmark, multistep_benchmark, shared_llm_benchmark

    return benchmark, shared_llm_benchmark, multistep_benchmark


def _load_json(path: Path) -> dict[str, Any] | None:
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _entry_score(entry: dict[str, Any]) -> float:
    try:
        return float(entry.get("score") or 0.0)
    except Exception:
        return 0.0


def _entry_pass_rate(entry: dict[str, Any]) -> float:
    value = entry.get("pass_rate")
    if value is None:
        results = entry.get("results")
        if not isinstance(results, list) or not results:
            return 0.0
        passed = sum(1 for item in results if isinstance(item, dict) and item.get("success"))
        return round(100.0 * passed / len(results), 1)
    try:
        return float(value)
    except Exception:
        return 0.0


def _entry_tokens_per_sec(entry: dict[str, Any]) -> float:
    value = entry.get("tokens_per_sec")
    if value is None:
        value = entry.get("tps")
    try:
        return float(value or 0.0)
    except Exception:
        return 0.0


def _collect_runs(aggregate_dir: Path, per_model_dir: Path, suite_type: str) -> dict[str, list[dict[str, Any]]]:
    """Return model id -> list of run summaries (oldest first) for one suite."""
    aggregate_globs = {
        "general": "benchmarks_*.json",
        "shared_llm": "shared_llm_benchmarks_*.json",
        "multistep": "multistep_benchmarks_*.json",
    }[suite_type]
    per_model_globs = {
        "general": "general_*.json",
        "shared_llm": "shared_*.json",
        "multistep": "multistep_*.json",
    }[suite_type]

    files: list[Path] = []
    if aggregate_dir.exists():
        files.extend(sorted(p for p in aggregate_dir.glob(aggregate_globs) if p.is_file()))
    if per_model_dir.exists():
        files.extend(sorted(p for p in per_model_dir.glob(per_model_globs) if p.is_file()))

    runs: dict[str, list[dict[str, Any]]] = {}

    def _add(model: str, generated_at: str, score: float, pass_rate: float, tokens_per_sec: float) -> None:
        if not model:
            return
        runs.setdefault(model, []).append(
            {
                "generated_at": generated_at,
                "score": score,
                "pass_rate": pass_rate,
                "tokens_per_sec": tokens_per_sec,
            }
        )

    for path in files:
        data = _load_json(path)
        if not data:
            continue
        generated_at = str(data.get("generated_at") or "")
        top_model = str(data.get("model") or "")
        entries: list[dict[str, Any]] = []
        if top_model:
            entries.append(data)
        else:
            results = data.get("results")
            if isinstance(results, list):
                entries = [r for r in results if isinstance(r, dict)]
        for entry in entries:
            model = top_model if top_model else str(entry.get("model") or "")
            _add(
                model,
                generated_at,
                _entry_score(entry),
                _entry_pass_rate(entry),
                _entry_tokens_per_sec(entry),
            )

    for model in runs:
        runs[model].sort(key=lambda r: str(r.get("generated_at") or ""))
    return runs


def _build_benchmarks_section() -> dict[str, Any]:
    """Latest run per suite plus top models and score deltas."""
    try:
        benchmark, shared_llm_benchmark, multistep_benchmark = _benchmark_instances()
        specs = (
            ("general", benchmark.RESULTS_DIR, benchmark.MODELS_DIR),
            ("shared_llm", shared_llm_benchmark.RESULTS_DIR, shared_llm_benchmark.MODELS_DIR),
            ("multistep", multistep_benchmark.RESULTS_DIR, multistep_benchmark.MODELS_DIR),
        )
    except Exception as exc:
        return {"generated_at": _now_iso(), "suites": [], "error": f"benchmarks: {exc}"}

    suites_out: list[dict[str, Any]] = []
    for suite_type, aggregate_dir, per_model_dir in specs:
        runs = _collect_runs(aggregate_dir, per_model_dir, suite_type)
        if not runs:
            suites_out.append({"type": suite_type, "run_date": None, "top_models": []})
            continue
        newest_generated_at = max(
            (str(runs[m][-1].get("generated_at") or "") for m in runs if runs[m]),
            default="",
        )
        ranked = sorted(runs, key=lambda m: _entry_score(runs[m][-1]), reverse=True)[:BENCH_TOP_MODELS]
        top: list[dict[str, Any]] = []
        for model in ranked:
            history = runs[model]
            latest = history[-1]
            previous_score = float(history[-2].get("score") or 0.0) if len(history) > 1 else None
            latest_score = float(latest.get("score") or 0.0)
            top.append(
                {
                    "model": model,
                    "score": latest_score,
                    "pass_rate": float(latest.get("pass_rate") or 0.0),
                    "tokens_per_sec": float(latest.get("tokens_per_sec") or 0.0),
                    "delta": None if previous_score is None else round(latest_score - previous_score, 3),
                    "run_date": str(latest.get("generated_at") or ""),
                }
            )
        suites_out.append(
            {
                "type": suite_type,
                "run_date": newest_generated_at or None,
                "top_models": top,
            }
        )
    return {"generated_at": _now_iso(), "suites": suites_out, "error": None}


# ---------------------------------------------------------------------------
# Section 2: new models across providers and local pulls
# ---------------------------------------------------------------------------


async def _fetch_provider_candidates(configured: dict[str, bool]) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Collect live model candidates from every configured provider that has credentials."""
    from online_providers import online_model_provider

    candidates: list[dict[str, Any]] = []
    errors: dict[str, str] = {}
    for provider_name, is_configured in sorted(configured.items()):
        if not is_configured:
            continue
        try:
            fetched = await online_model_provider.fetch_live_models(provider=provider_name)
        except Exception as exc:
            errors[f"provider:{provider_name}"] = str(exc)
            continue
        if isinstance(fetched, list):
            candidates.extend(fetched)
    return candidates, errors


def _build_provider_models(previous_seen: dict[str, str]) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Diff provider candidates plus tracker first-seen data against the prior snapshot."""
    new_models: list[dict[str, Any]] = []
    errors: dict[str, str] = {}
    candidates: list[dict[str, Any]] = []
    try:
        from online_providers import online_model_provider

        configured = online_model_provider.get_configured_providers()
        fetched, fetch_errors = asyncio.run(_fetch_provider_candidates(configured))
        errors.update(fetch_errors)
        candidates.extend(fetched)
    except Exception as exc:
        errors["provider"] = str(exc)

    for entry in _tracker_new_entries():
        if not isinstance(entry, dict):
            continue
        model_id = str(entry.get("id") or "")
        if not model_id or any(str(m.get("id") or "") == model_id for m in candidates):
            continue
        candidates.append(
            {
                "id": model_id,
                "name": model_id,
                "label": str(entry.get("label") or model_id),
                "provider": str(entry.get("source") or "local"),
                "free": True,
                "free_tier": "Local",
                "pricing_label": "Local",
                "context_length": 0,
                "description": f"Local model first seen {entry.get('first_seen_at') or ''}.",
                "source": "local",
                "first_seen_at": str(entry.get("first_seen_at") or ""),
            }
        )

    for candidate in candidates:
        model_id = str(candidate.get("id") or "")
        if not model_id or model_id in previous_seen:
            continue
        new_models.append(
            {
                "id": model_id,
                "provider": str(candidate.get("provider") or "unknown"),
                "free": bool(candidate.get("free")),
                "context_length": int(candidate.get("context_length") or 0),
                "first_seen_at": str(candidate.get("first_seen_at") or candidate.get("first_seen") or ""),
                "description": _snippet(str(candidate.get("description") or "")),
            }
        )

    new_models.sort(key=lambda e: str(e.get("first_seen_at") or ""), reverse=True)
    return new_models[:NEW_MODEL_LIMIT], errors


def _tracker_new_entries() -> list[dict[str, Any]]:
    from web.model_tracker import model_tracker

    summary = model_tracker.get_tracking_summary()
    entries: list[dict[str, Any]] = []
    raw = summary.get("newly_added") if isinstance(summary, dict) else None
    if isinstance(raw, list):
        entries = [e for e in raw if isinstance(e, dict)]
    return entries


# ---------------------------------------------------------------------------
# Section 3: Hugging Face GGUF repos that fit the local hardware
# ---------------------------------------------------------------------------


def _tracker_instance() -> Any:
    from web.model_tracker import model_tracker

    return model_tracker


def _installed_ids() -> set[str]:
    """Ids tracked locally that were never online models (i.e. pulled by the user)."""
    try:
        summary = _tracker_instance().get_tracking_summary()
        raw = summary.get("all_tracked") if isinstance(summary, dict) else None
        ids: set[str] = set()
        items = raw.values() if isinstance(raw, dict) else (raw or [])
        for item in items if isinstance(items, list) else []:
            if isinstance(item, dict) and item.get("id") and not item.get("is_online"):
                ids.add(str(item.get("id")))
        return ids
    except Exception:
        return set()


def _env_float(name: str, fallback: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return fallback
    try:
        return float(str(raw).strip())
    except Exception:
        return fallback


def _resolve_gpu_vram_gb() -> float:
    """Best-effort GPU VRAM total in GB via the compose service, else 0 (caller falls back)."""
    try:
        proc = subprocess.run(
            [
                "docker",
                "exec",
                "llama-server",
                "nvidia-smi",
                "--query-gpu=memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode == 0:
            for line in proc.stdout.splitlines():
                parts = [p.strip() for p in line.split(",") if p.strip()]
                if parts:
                    return float(parts[0]) / 1024.0
    except Exception:
        pass
    return 0.0


def _resolve_system_ram_gb() -> float:
    """System RAM in GB from /proc/meminfo, else 0 (caller falls back)."""
    try:
        with open("/proc/meminfo", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemTotal:"):
                    return float(line.split()[1]) / 1024.0 / 1024.0
    except Exception:
        pass
    return 0.0


def _hardware_budget() -> dict[str, Any]:
    """GPU VRAM total plus system RAM, with env overrides for tests and offline runs."""
    if os.environ.get("ALPACA_WHATS_NEW_VRAM_GB"):
        vram_gb = _env_float("ALPACA_WHATS_NEW_VRAM_GB", DEFAULT_VRAM_GB)
    else:
        vram_gb = _resolve_gpu_vram_gb() or DEFAULT_VRAM_GB
    if os.environ.get("ALPACA_WHATS_NEW_RAM_GB"):
        ram_gb = _env_float("ALPACA_WHATS_NEW_RAM_GB", DEFAULT_RAM_GB)
    else:
        ram_gb = _resolve_system_ram_gb() or DEFAULT_RAM_GB
    return {"vram_total_gb": vram_gb, "ram_gb": ram_gb}


def _estimate_quant_size(bytes: float) -> float:
    """Quantized model size in GB from a byte count."""
    return float(bytes or 0.0) / (1024.0 * 1024.0 * 1024.0)


def _classify_fit(quant_gb: float, vram_total_gb: float, ram_gb: float) -> str:
    """Return fits_gpu, fits_cpu_offload, or drop for a quantized model size in GB."""
    budget_gb = vram_total_gb * 0.85
    if quant_gb <= budget_gb and quant_gb <= vram_total_gb:
        return "fits_gpu"
    if quant_gb <= max(vram_total_gb, ram_gb):
        return "fits_cpu_offload"
    return "drop"


def _is_installed(model_id: str, installed_ids: set[str]) -> bool:
    """True when the model is already pulled locally."""
    return model_id in installed_ids


async def _hf_query(params: dict[str, Any], headers: dict[str, str]) -> list[dict[str, Any]]:
    async with httpx.AsyncClient(timeout=20.0) as client:
        resp = await client.get("https://huggingface.co/api/models", params=params, headers=headers)
        if resp.status_code != 200:
            raise RuntimeError(f"Hugging Face returned HTTP {resp.status_code}")
        payload = resp.json()
    repos = payload.get("models") if isinstance(payload, dict) else None
    if not isinstance(repos, list):
        raise RuntimeError("Hugging Face returned an unexpected payload")
    return [r for r in repos if isinstance(r, dict)]


async def _fetch_hf_candidates() -> list[dict[str, Any]]:
    """Top recent GGUF repos by downloads and likes, filtered to the last 60 days."""
    headers: dict[str, str] = {}
    token = os.environ.get("HUGGING_FACE_TOKEN") or os.environ.get("HF_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    downloads = await _hf_query({"filter": "gguf", "sort": "downloads", "direction": "-1", "limit": HF_LIMIT}, headers)
    likes = await _hf_query({"filter": "gguf", "sort": "likes", "direction": "-1", "limit": HF_LIMIT}, headers)

    by_repo: dict[str, dict[str, Any]] = {}
    for repo in [*downloads, *likes]:
        repo_id = str(repo.get("id") or "")
        if not repo_id or repo_id in by_repo:
            continue
        by_repo[repo_id] = repo

    budget = _hardware_budget()
    installed = _installed_ids()
    now_ts = datetime.now().timestamp()
    candidates: list[dict[str, Any]] = []
    for repo in by_repo.values():
        created_ms = float(repo.get("createdAt") or 0)
        created_ts = created_ms / 1000.0
        if created_ts and (now_ts - created_ts) / 86400.0 > HF_RECENT_DAYS:
            continue
        siblings = repo.get("siblings")
        quant_file: dict[str, Any] | None = None
        if isinstance(siblings, list):
            for sibling in siblings:
                if not isinstance(sibling, dict):
                    continue
                filename = str(sibling.get("rfilename") or "")
                if QUANT_NAME in filename and sibling.get("size"):
                    quant_file = {"filename": filename, "size": float(sibling.get("size") or 0.0)}
                    break
        if quant_file is None:
            continue
        quant_gb = _estimate_quant_size(quant_file.get("size") or 0.0)
        downloads_count = float(repo.get("downloads") or 0.0)
        likes_count = float(repo.get("likes") or 0.0)
        candidates.append(
            {
                "repo": str(repo.get("id") or ""),
                "quant": QUANT_NAME,
                "filename": str(quant_file.get("filename") or ""),
                "size_bytes": float(quant_file.get("size") or 0.0),
                "size_gb": quant_gb,
                "downloads": downloads_count,
                "likes": likes_count,
                "score": downloads_count + likes_count,
                "fits": _classify_fit(
                    quant_gb,
                    float(budget.get("vram_total_gb") or DEFAULT_VRAM_GB),
                    float(budget.get("ram_gb") or DEFAULT_RAM_GB),
                ),
                "installed": _is_installed(str(repo.get("id") or ""), installed),
                "created_at": created_ms,
            }
        )
    candidates.sort(key=lambda c: float(c.get("score") or 0.0), reverse=True)
    top_candidates = candidates[:HF_CANDIDATE_LIMIT]
    sizes = await _fetch_repo_sizes([str(c.get("repo") or "") for c in top_candidates if c.get("repo")])
    picks: list[dict[str, Any]] = []
    for candidate in top_candidates:
        repo_id = str(candidate.get("repo") or "")
        size_bytes = sizes.get(repo_id)
        if size_bytes is None:
            size_bytes = _estimate_param_size_gb(repo_id) * 1024.0 * 1024.0 * 1024.0
        candidate["size_bytes"] = size_bytes
        candidate["size_gb"] = _estimate_quant_size(size_bytes)
        candidate["fits"] = _classify_fit(
            float(candidate.get("size_gb") or 0.0),
            float(budget.get("vram_total_gb") or DEFAULT_VRAM_GB),
            float(budget.get("ram_gb") or DEFAULT_RAM_GB),
        )
        if candidate.get("fits") == "drop":
            continue
        candidate["pull_model"] = f"hf://{repo_id}/{candidate.get('filename')}"
        picks.append(candidate)
    return picks[:HF_TOP_COUNT]


async def _fetch_repo_sizes(repo_ids: list[str]) -> dict[str, float]:
    """Best-effort Q4_K_M size lookup per repo via the blob listing endpoint."""
    sizes: dict[str, float] = {}
    if not repo_ids:
        return sizes
    headers: dict[str, str] = {}
    token = os.environ.get("HUGGING_FACE_TOKEN") or os.environ.get("HF_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    async with httpx.AsyncClient(timeout=20.0) as client:
        tasks = [
            client.get(f"https://huggingface.co/api/models/{repo_id}", params={"blobs": "true"}, headers=headers)
            for repo_id in repo_ids
        ]
        responses = await asyncio.gather(*tasks, return_exceptions=True)
    for repo_id, resp in zip(repo_ids, responses, strict=False):
        if not isinstance(resp, httpx.Response) or resp.status_code != 200:
            continue
        payload = resp.json()
        siblings = payload.get("siblings") if isinstance(payload, dict) else None
        if not isinstance(siblings, list):
            continue
        for sibling in siblings:
            if not isinstance(sibling, dict):
                continue
            filename = str(sibling.get("rfilename") or "")
            if QUANT_NAME in filename and sibling.get("size"):
                sizes[repo_id] = float(sibling.get("size") or 0.0)
                break
    return sizes


def _estimate_param_size_gb(model_id: str) -> float:
    """Estimate a GGUF size in GB from the parameter count encoded in the repo name."""
    match = re.search(r"(\d+(?:\.\d+)?)\s*[bB]", str(model_id or ""))
    if not match:
        return 0.0
    return float(match.group(1)) * PARAM_TO_GB


def _build_hf_section() -> dict[str, Any]:
    """Top HF GGUF picks that fit local hardware. Errors land in the errors map."""
    try:
        picks = asyncio.run(_fetch_hf_candidates())
        return {"picks": picks, "error": None}
    except Exception as exc:
        return {"picks": [], "error": f"huggingface: {exc}"}


def register(app: Any) -> None:
    """Register the optional Whats New plugin. No-op when the kill switch is off."""
    if not whats_new_enabled():
        return
    app.register_blueprint(whats_new_bp)
    app.context_processor(_whats_new_context)


def _whats_new_context() -> dict[str, bool]:
    return {"whats_new_enabled": whats_new_enabled()}


@whats_new_bp.route("/api/whats-new")
def get_whats_new() -> tuple[Any, int]:
    """Return the cached Whats New snapshot, kicking off a refresh when stale."""
    if _cache_is_stale():
        _start_refresh()
    cache = _read_cache() or {}
    return (
        jsonify(
            {
                "enabled": whats_new_enabled(),
                "generated_at": cache.get("generated_at"),
                "benchmarks": cache.get("benchmarks") or {"generated_at": None, "suites": []},
                "provider_models": cache.get("provider_models") or {"new": [], "seen": {}},
                "hf_models": cache.get("hf_models") or {"picks": [], "error": None},
                "errors": cache.get("errors") or {},
            }
        ),
        200,
    )


@whats_new_bp.route("/api/whats-new/refresh", methods=["POST"])
def refresh_whats_new() -> tuple[Any, int]:
    """Start a background refresh unless one is already running."""
    started = _start_refresh()
    return jsonify({"started": started}), 200
