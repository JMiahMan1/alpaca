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
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from flask import Blueprint, jsonify

whats_new_bp = Blueprint("whats_new_bp", __name__)

ENABLED_ENV = "ALPACA_WHATS_NEW_ENABLED"
DEFAULT_ENABLED = True
REFRESH_INTERVAL_SECONDS = 6 * 60 * 60
CACHE_FILENAME = "cache.json"
DEFAULT_VRAM_GB = 8.0
DEFAULT_RAM_GB = 32.0
GPU_FIT_FRACTION = 0.85
CPU_OFFLOAD_FIT_FRACTION = 0.7
QUANT_NAME = "Q4_K_M"
QUANT_MATCH = "q4_k_m"
# Path or file tokens that mark auxiliary models shipped beside the real GGUF
# (draft heads, projectors, embeddings vocab, calibration data). Pulling one of
# these instead of the model is useless, so they never become a pick.
HELPER_FILE_TOKENS = (
    "mmproj",
    "draft",
    "dflash",
    "mtp",
    "eagle",
    "speculative",
    "projector",
    "vocab",
    "imatrix",
)
SPLIT_SUFFIX_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
PARAM_TO_GB = 0.6
HF_LIMIT = 100
HF_RECENT_DAYS = 60
HF_CANDIDATE_LIMIT = 25
HF_TOP_COUNT = 15
LLM_PIPELINE_TAGS = ("text-generation", "image-text-to-text")
NEW_MODEL_LIMIT = 30
BENCH_TOP_MODELS = 3
SNIPPET_MAX_CHARS = 160
DEFAULT_PROXY_URL = "http://host.docker.internal:11434"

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
    return datetime.now(UTC).isoformat()


def _parse_iso_timestamp(value: Any) -> datetime | None:
    """Parse an ISO-8601 timestamp into an aware UTC datetime, or None."""
    text = str(value or "").strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed


def _stamp_sort(stamp: str) -> float:
    parsed = _parse_iso_timestamp(stamp)
    if parsed is None:
        return 0.0
    return parsed.timestamp()


def _cache_is_stale() -> bool:
    data = _read_cache()
    if not data:
        return True
    generated_at = str(data.get("generated_at") or "")
    if not generated_at:
        return True
    generated = _parse_iso_timestamp(generated_at)
    if generated is None:
        return True
    age = (datetime.now(UTC) - generated).total_seconds()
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
    previous_section = previous.get("provider_models")
    raw_seen = previous_section.get("seen") if isinstance(previous_section, dict) else None
    previous_seen: dict[str, str] = {}
    if isinstance(raw_seen, dict):
        previous_seen = {str(k): str(v) for k, v in raw_seen.items() if k}
    is_baseline = not previous_seen
    errors: dict[str, str] = {}

    benchmarks_section = _build_benchmarks_section()
    if benchmarks_section.get("error"):
        errors["benchmarks"] = str(benchmarks_section.get("error"))

    provider_section, provider_errors = _build_provider_models(previous_seen, is_baseline)
    errors.update(provider_errors)

    hf_section = _build_hf_section()
    if hf_section.get("error"):
        errors["huggingface"] = str(hf_section.get("error"))

    snapshot: dict[str, Any] = {
        "generated_at": _now_iso(),
        "benchmarks": benchmarks_section,
        "provider_models": provider_section,
        "hf_models": hf_section,
        "errors": errors,
    }
    _write_cache(snapshot)
    return snapshot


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


def _entry_score(entry: dict[str, Any]) -> float | None:
    """Overall score from ``overall_score``; suites without one report None."""
    value = entry.get("overall_score")
    if value is None:
        return None
    try:
        return float(value)
    except Exception:
        return None


def _entry_pass_rate(entry: dict[str, Any]) -> float | None:
    """Derive a pass percentage; None when nothing reliable is present."""
    pass_rates = entry.get("pass_rates")
    if isinstance(pass_rates, dict) and pass_rates:
        rates: list[float] = []
        for item in pass_rates.values():
            if not isinstance(item, dict):
                continue
            rate = item.get("pass_rate")
            if rate is None:
                continue
            try:
                rates.append(float(rate))
            except Exception:
                continue
        if rates:
            return round(100.0 * sum(rates) / len(rates), 1)
    tests_run = 0
    tests_passed = 0
    for key, value in entry.items():
        if not key.startswith("category_") or not isinstance(value, dict):
            continue
        try:
            tests_run += int(value.get("tests_run") or 0)
            tests_passed += int(value.get("tests_passed") or 0)
        except Exception:
            continue
    if tests_run > 0:
        return round(100.0 * tests_passed / tests_run, 1)
    tasks = entry.get("tasks")
    if isinstance(tasks, list) and tasks:
        passed = sum(1 for task in tasks if isinstance(task, dict) and task.get("success"))
        return round(100.0 * passed / len(tasks), 1)
    return None


def _entry_tokens_per_sec(entry: dict[str, Any]) -> float | None:
    metrics = entry.get("performance_metrics")
    if isinstance(metrics, dict):
        avg_tps = metrics.get("avg_tps")
        if avg_tps is None:
            return None
        try:
            return float(avg_tps)
        except Exception:
            return None
    return None


def _rank_key(entry: dict[str, Any]) -> tuple[float, float]:
    return (_entry_score(entry) or -1.0, _entry_pass_rate(entry) or -1.0)


def _collect_runs(aggregate_dir: Path, per_model_dir: Path, suite_type: str) -> dict[str, list[dict[str, Any]]]:
    """Return model id -> run entries (oldest first) for one suite.

    Reads run snapshots plus per-model files and dedupes by (model, run_id),
    keeping the entry with the newest timestamp.
    """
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

    keyed: dict[tuple[str, str], dict[str, Any]] = {}
    for path in files:
        data = _load_json(path)
        if not data:
            continue
        file_generated_at = str(data.get("generated_at") or "")
        entries: list[dict[str, Any]] = []
        results = data.get("results")
        if isinstance(results, list):
            entries = [r for r in results if isinstance(r, dict) and r.get("model")]
        elif data.get("model"):
            entries = [data]
        for entry in entries:
            model = str(entry.get("model") or "")
            if not model:
                continue
            stamp = str(entry.get("timestamp") or file_generated_at)
            run_key = str(entry.get("run_id") or stamp)
            dedupe_key = (model, run_key)
            existing = keyed.get(dedupe_key)
            if existing is not None and _stamp_sort(str(existing.get("_stamp") or "")) > _stamp_sort(stamp):
                continue
            keyed[dedupe_key] = {**entry, "_stamp": stamp}

    runs: dict[str, list[dict[str, Any]]] = {}
    for (model, _run_key), entry in keyed.items():
        runs.setdefault(model, []).append(entry)
    for model in runs:
        runs[model].sort(key=lambda e: _stamp_sort(str(e.get("_stamp") or "")))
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
        ranked = sorted(runs, key=lambda m: _rank_key(runs[m][-1]), reverse=True)[:BENCH_TOP_MODELS]
        top: list[dict[str, Any]] = []
        newest_stamp = ""
        for model in ranked:
            history = runs[model]
            latest = history[-1]
            latest_score = _entry_score(latest)
            previous_score = _entry_score(history[-2]) if len(history) > 1 else None
            delta: float | None = None
            if latest_score is not None and previous_score is not None:
                delta = round(latest_score - previous_score, 3)
            stamp = str(latest.get("_stamp") or "")
            if _stamp_sort(stamp) > _stamp_sort(newest_stamp):
                newest_stamp = stamp
            top.append(
                {
                    "model": model,
                    "score": latest_score,
                    "letter": str(latest.get("overall_letter") or "") or None,
                    "pass_rate": _entry_pass_rate(latest),
                    "tokens_per_sec": _entry_tokens_per_sec(latest),
                    "delta": delta,
                    "run_date": stamp or None,
                }
            )
        suites_out.append(
            {
                "type": suite_type,
                "run_date": newest_stamp or None,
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


def _build_provider_models(previous_seen: dict[str, str], is_baseline: bool) -> tuple[dict[str, Any], dict[str, str]]:
    """Diff provider candidates plus tracker first-seen data against the seen map.

    On the first refresh (baseline) every provider model is recorded in the
    seen map but only locally pulled models are listed; afterwards any id not
    in the seen map is reported as new.
    """
    errors: dict[str, str] = {}
    seen: dict[str, str] = {str(k): str(v) for k, v in (previous_seen or {}).items()}
    now_iso = _now_iso()
    candidates: list[dict[str, Any]] = []
    try:
        from online_providers import online_model_provider

        configured = online_model_provider.get_configured_providers()
        fetched, fetch_errors = asyncio.run(_fetch_provider_candidates(configured))
        errors.update(fetch_errors)
        candidates.extend(fetched)
    except Exception as exc:
        errors["provider"] = str(exc)

    provider_ids = {str(c.get("id") or "") for c in candidates}
    for entry in _tracker_new_entries():
        if not isinstance(entry, dict):
            continue
        model_id = str(entry.get("id") or "")
        if not model_id or model_id in provider_ids:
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

    new_models: list[dict[str, Any]] = []
    provider_count = 0
    for candidate in candidates:
        model_id = str(candidate.get("id") or "")
        if not model_id:
            continue
        is_local = candidate.get("source") == "local"
        if not is_local:
            provider_count += 1
        first_seen = seen.get(model_id)
        if first_seen is None:
            first_seen = str(candidate.get("first_seen_at") or "") if is_local else now_iso
            seen[model_id] = first_seen
            if is_baseline and not is_local:
                continue
            new_models.append(
                {
                    "id": model_id,
                    "provider": str(candidate.get("provider") or "unknown"),
                    "free": bool(candidate.get("free")),
                    "context_length": int(candidate.get("context_length") or 0),
                    "first_seen_at": first_seen,
                    "description": _snippet(str(candidate.get("description") or "")),
                }
            )

    new_models.sort(key=lambda e: str(e.get("first_seen_at") or ""), reverse=True)
    note = ""
    if is_baseline:
        note = f"Watching {provider_count} provider models; new ones will appear here."
    section: dict[str, Any] = {
        "new": new_models[:NEW_MODEL_LIMIT],
        "seen": seen,
        "baseline": is_baseline,
        "watching": provider_count,
        "note": note,
    }
    return section, errors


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
        items: list[Any] = []
        if isinstance(raw, dict):
            items = list(raw.values())
        elif isinstance(raw, list):
            items = raw
        ids: set[str] = set()
        for item in items:
            if isinstance(item, dict) and item.get("id") and not item.get("is_online"):
                ids.add(str(item.get("id")))
        return ids
    except Exception:
        return set()


def _normalize_model_key(value: Any) -> str:
    """Lowercase, drop a .gguf suffix, and remove all non-alphanumerics."""
    text = str(value or "").strip().lower()
    if text.endswith(".gguf"):
        text = text[: -len(".gguf")]
    return re.sub(r"[^a-z0-9]", "", text)


def _is_installed(repo_id: str, filename: str, installed_keys: set[str]) -> bool:
    """Fuzzy match a repo/file against local tracker ids like ``family:quant``."""
    if not installed_keys:
        return False
    candidates = [repo_id, repo_id.rsplit("/", 1)[-1], filename]
    return any(_normalize_model_key(c) in installed_keys for c in candidates if c)


def _env_float(name: str, fallback: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return fallback
    try:
        return float(str(raw).strip())
    except Exception:
        return fallback


def _proxy_base_url() -> str:
    return (os.environ.get("PROXY_URL") or DEFAULT_PROXY_URL).rstrip("/")


def _probe_proxy_hardware() -> tuple[float, float] | None:
    """(vram_gb, ram_gb) from the proxy /admin/system endpoint, or None."""
    try:
        resp = httpx.get(f"{_proxy_base_url()}/admin/system", timeout=3.0)
        if resp.status_code != 200:
            return None
        payload = resp.json()
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    vram_gb = 0.0
    gpu_info = payload.get("gpu_info")
    if isinstance(gpu_info, list):
        total_mb = 0.0
        for gpu in gpu_info:
            if isinstance(gpu, dict):
                try:
                    total_mb += float(gpu.get("total_mb") or 0.0)
                except Exception:
                    continue
        vram_gb = total_mb / 1024.0
    ram_gb = 0.0
    ram_usage = payload.get("ram_usage")
    if isinstance(ram_usage, dict):
        try:
            ram_gb = float(ram_usage.get("total_gb") or 0.0)
        except Exception:
            ram_gb = 0.0
    if vram_gb <= 0 and ram_gb <= 0:
        return None
    return vram_gb, ram_gb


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
    probed_vram, probed_ram = _probe_proxy_hardware() or (0.0, 0.0)
    if os.environ.get("ALPACA_WHATS_NEW_VRAM_GB"):
        vram_gb = _env_float("ALPACA_WHATS_NEW_VRAM_GB", DEFAULT_VRAM_GB)
    else:
        vram_gb = probed_vram or DEFAULT_VRAM_GB
    if os.environ.get("ALPACA_WHATS_NEW_RAM_GB"):
        ram_gb = _env_float("ALPACA_WHATS_NEW_RAM_GB", DEFAULT_RAM_GB)
    else:
        ram_gb = probed_ram or _resolve_system_ram_gb() or DEFAULT_RAM_GB
    return {"vram_total_gb": vram_gb, "ram_gb": ram_gb}


def _gb_to_bytes(gb: float) -> float:
    return float(gb or 0.0) * 1024.0 * 1024.0 * 1024.0


def _bytes_to_gb(size_bytes: float) -> float:
    return float(size_bytes or 0.0) / (1024.0 * 1024.0 * 1024.0)


def _classify_fit(quant_gb: float, vram_total_gb: float, ram_gb: float) -> str:
    """Return fits_gpu, fits_cpu_offload, or drop for a quantized model size in GB."""
    if quant_gb <= 0:
        return "drop"
    if quant_gb <= vram_total_gb * GPU_FIT_FRACTION:
        return "fits_gpu"
    if quant_gb <= (vram_total_gb + ram_gb) * CPU_OFFLOAD_FIT_FRACTION:
        return "fits_cpu_offload"
    return "drop"


def _hf_headers() -> dict[str, str]:
    headers: dict[str, str] = {}
    token = os.environ.get("HUGGING_FACE_TOKEN") or os.environ.get("HF_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _is_llm_repo(repo: dict[str, Any]) -> bool:
    """Skip repos that are not text-generation or vision-language models."""
    pipeline = str(repo.get("pipeline_tag") or "")
    if pipeline:
        return pipeline in LLM_PIPELINE_TAGS
    tags = repo.get("tags")
    if isinstance(tags, list) and tags:
        return any(str(tag) == "text-generation" for tag in tags)
    return True


def _is_helper_file(filename: str) -> bool:
    """True for auxiliary GGUF files (draft heads, projectors, imatrix, ...)."""
    lowered = str(filename or "").lower()
    return any(token in lowered for token in HELPER_FILE_TOKENS)


def _split_group(filename: str) -> tuple[str, int] | None:
    """Split a ``-00001-of-0000N.gguf`` name into (prefix, part count)."""
    match = SPLIT_SUFFIX_RE.search(str(filename or ""))
    if not match:
        return None
    return str(filename)[: match.start()], int(match.group(2))


def _filter_quant_files(siblings: Any) -> list[tuple[str, float | None]]:
    """Preferred-quant .gguf siblings as (filename, size), root files first.

    Helper files are dropped: nested draft heads frequently also carry the
    preferred quant name, so a plain first-match pick grabs the wrong file.
    """
    if not isinstance(siblings, list):
        return []
    found: list[tuple[str, float | None]] = []
    for sibling in siblings:
        if not isinstance(sibling, dict):
            continue
        filename = str(sibling.get("rfilename") or "")
        lowered = filename.lower()
        if not lowered.endswith(".gguf") or QUANT_MATCH not in lowered:
            continue
        if _is_helper_file(filename):
            continue
        raw_size = sibling.get("size")
        try:
            size_bytes: float | None = float(raw_size) if raw_size is not None else None
        except (TypeError, ValueError):
            size_bytes = None
        found.append((filename, size_bytes))
    found.sort(key=lambda item: (item[0].count("/"), item[0].lower()))
    return found


def _select_quant_file(siblings: Any) -> dict[str, Any] | None:
    """Pick the preferred-quant model file, summing split shards for its size.

    Returns ``filename`` (the first shard for split models, matching how
    alpaca-puller downloads a single file), ``size_bytes`` (all shards summed
    when the full split set is listed), and ``size_estimated`` (True when no
    real size could be read).
    """
    candidates = _filter_quant_files(siblings)
    if not candidates:
        return None
    filename, size_bytes = candidates[0]
    split = _split_group(filename)
    if split is None:
        return {"filename": filename, "size_bytes": size_bytes, "size_estimated": size_bytes is None}
    prefix, total_parts = split
    parts = [item for item in candidates if (_split_group(item[0]) or ("", 0))[0] == prefix]
    parts.sort(key=lambda item: item[0])
    first_name, first_size = parts[0]
    if len(parts) == total_parts and all(size is not None for _, size in parts):
        total = sum(float(size) for _, size in parts if size is not None)
        return {"filename": first_name, "size_bytes": total, "size_estimated": False}
    return {"filename": first_name, "size_bytes": first_size, "size_estimated": True}


def _pick_quant_filename(siblings: Any) -> str:
    """First preferred-quant model filename, ignoring helper files."""
    selected = _select_quant_file(siblings)
    return str((selected or {}).get("filename") or "")


async def _hf_query(params: dict[str, Any], headers: dict[str, str]) -> list[dict[str, Any]]:
    async with httpx.AsyncClient(timeout=20.0) as client:
        resp = await client.get("https://huggingface.co/api/models", params=params, headers=headers)
        if resp.status_code != 200:
            raise RuntimeError(f"Hugging Face returned HTTP {resp.status_code}")
        payload = resp.json()
    if not isinstance(payload, list):
        raise RuntimeError("Hugging Face returned an unexpected payload")
    return [r for r in payload if isinstance(r, dict)]


async def _fetch_hf_candidates() -> list[dict[str, Any]]:
    """Top recent GGUF repos by downloads and likes, filtered to the last 60 days."""
    headers = _hf_headers()
    downloads = await _hf_query(
        {"filter": "gguf", "sort": "downloads", "direction": "-1", "limit": HF_LIMIT, "full": "true"},
        headers,
    )
    likes = await _hf_query(
        {"filter": "gguf", "sort": "likes", "direction": "-1", "limit": HF_LIMIT, "full": "true"},
        headers,
    )

    by_repo: dict[str, dict[str, Any]] = {}
    for repo in [*downloads, *likes]:
        repo_id = str(repo.get("id") or "")
        if not repo_id or repo_id in by_repo:
            continue
        if not _is_llm_repo(repo):
            continue
        created = _parse_iso_timestamp(repo.get("createdAt"))
        if created is not None and (datetime.now(UTC) - created).total_seconds() > HF_RECENT_DAYS * 86400.0:
            continue
        by_repo[repo_id] = repo

    ranked = sorted(
        by_repo.values(),
        key=lambda r: float(r.get("downloads") or 0.0) + float(r.get("likes") or 0.0),
        reverse=True,
    )[:HF_CANDIDATE_LIMIT]
    if not ranked:
        return []

    budget = _hardware_budget()
    vram_gb = float(budget.get("vram_total_gb") or DEFAULT_VRAM_GB)
    ram_gb = float(budget.get("ram_gb") or DEFAULT_RAM_GB)
    installed_keys = {_normalize_model_key(i) for i in _installed_ids()}

    repo_ids = [str(r.get("id") or "") for r in ranked]
    sizes = await _fetch_repo_sizes(repo_ids)

    picks: list[dict[str, Any]] = []
    for repo in ranked:
        repo_id = str(repo.get("id") or "")
        size_info = sizes.get(repo_id)
        filename = ""
        size_bytes = 0.0
        size_estimated = False
        if isinstance(size_info, dict):
            filename = str(size_info.get("filename") or "")
            size_bytes = float(size_info.get("size_bytes") or 0.0)
            size_estimated = bool(size_info.get("size_estimated"))
        if not filename:
            filename = _pick_quant_filename(repo.get("siblings"))
        if size_bytes <= 0:
            size_bytes = _gb_to_bytes(_estimate_param_size_gb(repo_id))
            size_estimated = True
        quant_gb = _bytes_to_gb(size_bytes)
        fits = _classify_fit(quant_gb, vram_gb, ram_gb)
        if fits == "drop":
            continue
        picks.append(
            {
                "repo": repo_id,
                "quant": QUANT_NAME,
                "filename": filename,
                "size_bytes": size_bytes,
                "size_gb": quant_gb,
                "size_estimated": size_estimated,
                "downloads": float(repo.get("downloads") or 0.0),
                "likes": float(repo.get("likes") or 0.0),
                "score": float(repo.get("downloads") or 0.0) + float(repo.get("likes") or 0.0),
                "fits": fits,
                "installed": _is_installed(repo_id, filename, installed_keys),
                "created_at": str(repo.get("createdAt") or "") or None,
                "pull_model": f"hf://{repo_id}/{filename}" if filename else None,
            }
        )
    picks.sort(key=lambda c: float(c.get("score") or 0.0), reverse=True)
    return picks[:HF_TOP_COUNT]


async def _fetch_repo_sizes(repo_ids: list[str]) -> dict[str, dict[str, Any]]:
    """Best-effort preferred-quant filename and size per repo via the blob listing."""
    sizes: dict[str, dict[str, Any]] = {}
    if not repo_ids:
        return sizes
    headers = _hf_headers()
    async with httpx.AsyncClient(timeout=20.0) as client:
        tasks = [
            client.get(f"https://huggingface.co/api/models/{repo_id}", params={"blobs": "true"}, headers=headers)
            for repo_id in repo_ids
        ]
        responses = await asyncio.gather(*tasks, return_exceptions=True)
    for repo_id, resp in zip(repo_ids, responses, strict=False):
        if not isinstance(resp, httpx.Response) or resp.status_code != 200:
            continue
        try:
            payload = resp.json()
        except Exception:
            continue
        siblings = payload.get("siblings") if isinstance(payload, dict) else None
        if not isinstance(siblings, list):
            continue
        selected = _select_quant_file(siblings)
        if selected and selected.get("filename"):
            sizes[repo_id] = selected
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
                "provider_models": cache.get("provider_models")
                or {"new": [], "seen": {}, "baseline": False, "watching": 0, "note": ""},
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
