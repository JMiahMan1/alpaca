"""Coverage for the optional "What's New" plugin.

Covers the env kill switch, the cached snapshot endpoints, the benchmark
summary logic against fixture run files, the provider diff, the Hugging Face
fit classification, and the tab wiring declared in the dashboard template.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime
from pathlib import Path

import pytest
from flask import Flask

from web import whats_new
from web.app import app, benchmark

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


@pytest.fixture(autouse=True)
def _reset_refresh_state():
    whats_new._refresh_in_flight = False
    yield
    whats_new._refresh_in_flight = False


def _fake_refresh_worker():
    whats_new._refresh_once()


def _write_cache(tmp_path, monkeypatch, payload: dict) -> Path:
    cache_dir = tmp_path / "whats_new"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / "cache.json"
    cache_file.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setenv("ALPACA_WHATS_NEW_CACHE_DIR", str(cache_dir))
    return cache_file


def _fresh_snapshot() -> dict:
    return {
        "generated_at": datetime.now().isoformat(),
        "benchmarks": {"generated_at": None, "suites": [], "error": None},
        "provider_models": {"new": [], "seen": {}},
        "hf_models": {"picks": [], "error": None},
        "errors": {},
    }


# ---------------------------------------------------------------------------
# Kill switch + endpoints
# ---------------------------------------------------------------------------


def test_disabled_env_skips_blueprint_and_endpoint(monkeypatch):
    monkeypatch.setenv("ALPACA_WHATS_NEW_ENABLED", "0")
    fresh = Flask(__name__)
    whats_new.register(fresh)
    assert "whats_new_bp" not in fresh.blueprints
    assert fresh.test_client().get("/api/whats-new").status_code == 404


def test_enabled_env_registers_blueprint(monkeypatch, tmp_path):
    monkeypatch.delenv("ALPACA_WHATS_NEW_ENABLED", raising=False)
    monkeypatch.setenv("ALPACA_WHATS_NEW_CACHE_DIR", str(tmp_path / "whats_new"))
    monkeypatch.setattr(whats_new, "_refresh_once", lambda: {"generated_at": whats_new._now_iso()})
    fresh = Flask(__name__)
    whats_new.register(fresh)
    assert "whats_new_bp" in fresh.blueprints
    assert fresh.test_client().get("/api/whats-new").status_code == 200


def test_get_whats_new_reads_cached_snapshot(client, tmp_path, monkeypatch):
    snapshot = _fresh_snapshot()
    _write_cache(tmp_path, monkeypatch, snapshot)
    resp = client.get("/api/whats-new")
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["enabled"] is True
    assert body["generated_at"] == snapshot["generated_at"]
    assert body["benchmarks"]["suites"] == []
    assert body["provider_models"]["new"] == []
    assert body["hf_models"]["picks"] == []
    assert body["errors"] == {}


def test_refresh_dedupes_while_a_refresh_is_running(monkeypatch, tmp_path):
    monkeypatch.setenv("ALPACA_WHATS_NEW_CACHE_DIR", str(tmp_path / "whats_new"))
    monkeypatch.setattr(whats_new, "_refresh_worker", _fake_refresh_worker)
    monkeypatch.setattr(whats_new, "_refresh_once", lambda: {"generated_at": whats_new._now_iso()})

    assert whats_new._start_refresh() is True
    assert whats_new._start_refresh() is False


def test_refresh_endpoint_reports_started_state(client, tmp_path, monkeypatch):
    monkeypatch.setenv("ALPACA_WHATS_NEW_CACHE_DIR", str(tmp_path / "whats_new"))
    monkeypatch.setattr(whats_new, "_refresh_worker", _fake_refresh_worker)
    monkeypatch.setattr(whats_new, "_refresh_once", lambda: {"generated_at": whats_new._now_iso()})
    resp = client.post("/api/whats-new/refresh")
    assert resp.status_code == 200
    assert resp.get_json()["started"] is True
    resp_again = client.post("/api/whats-new/refresh")
    assert resp_again.get_json()["started"] is False


# ---------------------------------------------------------------------------
# Benchmarks section
# ---------------------------------------------------------------------------


def test_benchmarks_section_picks_newest_run_and_top_winner(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    data_dir = tmp_path / "data" / "llm_benchmarks"
    data_dir.mkdir(parents=True, exist_ok=True)
    models_dir = data_dir / "models"
    models_dir.mkdir(exist_ok=True)

    run_one = {
        "generated_at": "2026-11-01T12:00:00",
        "results": [
            {"model": "qwen3.6-35b-a3b:q4_k_m", "score": 0.80, "pass_rate": 0.9, "tokens_per_sec": 30.0},
            {"model": "llama3.1:8b", "score": 0.70, "pass_rate": 0.85, "tokens_per_sec": 20.0},
        ],
    }
    run_two = {
        "generated_at": "2026-11-15T13:00:00",
        "results": [
            {"model": "qwen3.6-35b-a3b:q4_k_m", "score": 0.90, "pass_rate": 0.95, "tokens_per_sec": 25.0},
            {"model": "llama3.1:8b", "score": 0.75, "pass_rate": 0.88, "tokens_per_sec": 22.0},
        ],
    }
    (data_dir / "benchmarks_20261101_120000_direct.json").write_text(json.dumps(run_one), encoding="utf-8")
    (data_dir / "benchmarks_20261115_130000_direct.json").write_text(json.dumps(run_two), encoding="utf-8")

    monkeypatch.setattr(benchmark, "RESULTS_DIR", data_dir)
    monkeypatch.setattr(benchmark, "MODELS_DIR", models_dir)

    section = whats_new._build_benchmarks_section()
    assert section["error"] is None
    general = [s for s in section["suites"] if s["type"] == "general"]
    assert len(general) == 1
    suite = general[0]
    assert suite["run_date"] == "2026-11-15T13:00:00"
    top = suite["top_models"]
    assert len(top) == 2
    assert top[0]["model"] == "qwen3.6-35b-a3b:q4_k_m"
    assert top[0]["score"] == 0.9
    assert top[0]["delta"] == pytest.approx(0.1)
    assert top[0]["pass_rate"] == 0.95


# ---------------------------------------------------------------------------
# Provider diff
# ---------------------------------------------------------------------------


async def _fake_fetch(configured):
    return (
        [
            {"id": "openrouter:already-seen-model", "provider": "openrouter", "free": True, "context_length": 32768, "description": "Old model."},
            {"id": "openrouter:brand-new-model", "provider": "openrouter", "free": True, "context_length": 131072, "description": "A brand new free model."},
        ],
        {},
    )


async def _failing_fetch(configured):
    return [], {"provider:openrouter": "boom"}


def test_provider_diff_reports_only_unseen_models(monkeypatch, tmp_path):
    monkeypatch.setenv("ALPACA_WHATS_NEW_CACHE_DIR", str(tmp_path / "whats_new"))
    monkeypatch.setattr(whats_new, "_fetch_provider_candidates", _fake_fetch)
    monkeypatch.setattr(whats_new, "_tracker_new_entries", lambda: [])

    previous_seen = {"openrouter:already-seen-model": "2026-08-01T00:00:00"}
    new_models, errors = whats_new._build_provider_models(previous_seen)
    assert errors == {}
    assert [m["id"] for m in new_models] == ["openrouter:brand-new-model"]


def test_provider_failure_goes_into_errors_without_raising(monkeypatch, tmp_path):
    monkeypatch.setenv("ALPACA_WHATS_NEW_CACHE_DIR", str(tmp_path / "whats_new"))
    monkeypatch.setattr(whats_new, "_fetch_provider_candidates", _failing_fetch)
    monkeypatch.setattr(whats_new, "_tracker_new_entries", lambda: [])

    new_models, errors = whats_new._build_provider_models({})
    assert new_models == []
    assert errors.get("provider:openrouter") == "boom"


# ---------------------------------------------------------------------------
# Hugging Face fit classification
# ---------------------------------------------------------------------------


def _hf_repo(repo_id: str, size: float, downloads: float, likes: float, created_ms: float) -> dict:
    return {
        "id": repo_id,
        "createdAt": created_ms,
        "siblings": [{"rfilename": repo_id.split("/")[-1] + "-Q4_K_M.gguf", "size": size}],
        "downloads": downloads,
        "likes": likes,
    }


async def _fake_hf_query(params, headers):
    if params.get("sort") == "downloads":
        now_ms = datetime.now().timestamp() * 1000
        return [
            _hf_repo("org/tiny-7b-small", 8e9, 100.0, 20.0, now_ms),
            _hf_repo("org/qwen-235b-big", 40e9, 50.0, 5.0, now_ms),
            _hf_repo("org/old-model", 8e9, 99.0, 99.0, now_ms - (200 * 86400 * 1000)),
        ]
    return []


async def _fake_repo_sizes(repo_ids):
    return {"org/tiny-7b-small": 8e9}


async def _empty_repo_sizes(repo_ids):
    return {}


def test_hf_section_filters_fits_and_marks_installed(monkeypatch, tmp_path):
    monkeypatch.setenv("ALPACA_WHATS_NEW_CACHE_DIR", str(tmp_path / "whats_new"))
    monkeypatch.setenv("ALPACA_WHATS_NEW_VRAM_GB", "24")
    monkeypatch.setenv("ALPACA_WHATS_NEW_RAM_GB", "32")
    monkeypatch.setattr(whats_new, "_hf_query", _fake_hf_query)
    monkeypatch.setattr(whats_new, "_fetch_repo_sizes", _fake_repo_sizes)
    monkeypatch.setattr(whats_new, "_installed_ids", lambda: {"org/tiny-7b-small"})

    picks = asyncio.run(whats_new._fetch_hf_candidates())
    assert len(picks) == 1
    pick = picks[0]
    assert pick["repo"] == "org/tiny-7b-small"
    assert pick["installed"] is True
    assert pick["fits"] == "fits_gpu"
    assert pick["pull_model"].startswith("hf://org/tiny-7b-small/")


def test_hf_section_falls_back_to_param_count_size(monkeypatch, tmp_path):
    monkeypatch.setenv("ALPACA_WHATS_NEW_CACHE_DIR", str(tmp_path / "whats_new"))
    monkeypatch.setenv("ALPACA_WHATS_NEW_VRAM_GB", "24")
    monkeypatch.setenv("ALPACA_WHATS_NEW_RAM_GB", "32")
    monkeypatch.setattr(whats_new, "_hf_query", _fake_hf_query)
    monkeypatch.setattr(whats_new, "_fetch_repo_sizes", _empty_repo_sizes)
    monkeypatch.setattr(whats_new, "_installed_ids", lambda: set())

    picks = asyncio.run(whats_new._fetch_hf_candidates())
    assert len(picks) == 1
    tiny = [p for p in picks if p["repo"] == "org/tiny-7b-small"]
    assert tiny
    assert tiny[0]["size_gb"] == pytest.approx(7.0 * 0.6, abs=0.1)


async def _hf_error(_params, _headers):
    raise RuntimeError("huggingface down")


def test_hf_section_records_error_without_raising(monkeypatch, tmp_path):
    monkeypatch.setenv("ALPACA_WHATS_NEW_CACHE_DIR", str(tmp_path / "whats_new"))
    monkeypatch.setattr(whats_new, "_hf_query", _hf_error)

    section = whats_new._build_hf_section()
    assert section["picks"] == []
    assert "huggingface" in str(section["error"])


# ---------------------------------------------------------------------------
# Template wiring
# ---------------------------------------------------------------------------


def test_index_declares_the_whats_new_tab():
    html = (ROOT / "web" / "templates" / "index.html").read_text(encoding="utf-8")
    assert 'id="view-whats-new"' in html
    assert 'id="whats-new-root"' in html
    assert 'id="tab-btn-whats-new"' in html
    assert "whats_new.js" in html
    assert "{% if whats_new_enabled %}" in html


def test_dashboard_switch_tab_handles_whats_new():
    js = (ROOT / "web" / "static" / "js" / "dashboard.js").read_text(encoding="utf-8")
    assert "switchTab('whats-new')" in js
