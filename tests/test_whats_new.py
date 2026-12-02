"""Coverage for the optional "What's New" plugin.

Covers the env kill switch, the cached snapshot endpoints, the benchmark
summary logic against fixture run files in the real ``all_benchmarks_latest``
shape, the provider seen-map diff, the Hugging Face fit classification against
the real HF list/blob payload shapes, and the tab wiring declared in the
dashboard template. All remote calls are faked; no sockets are opened.
"""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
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
        "generated_at": whats_new._now_iso(),
        "benchmarks": {"generated_at": None, "suites": [], "error": None},
        "provider_models": {"new": [], "seen": {}, "baseline": False, "watching": 0, "note": ""},
        "hf_models": {"picks": [], "error": None},
        "errors": {},
    }


def _recent_iso(days_ago: float = 0.0) -> str:
    return (datetime.now(UTC) - timedelta(days=days_ago)).isoformat()


# ---------------------------------------------------------------------------
# Kill switch + endpoints
# ---------------------------------------------------------------------------


def test_disabled_env_skips_blueprint_and_endpoint(monkeypatch):
    monkeypatch.setenv("ALPACA_WHATS_NEW_ENABLED", "0")
    fresh = Flask(__name__)
    whats_new.register(fresh)
    assert "whats_new_bp" not in fresh.blueprints
    assert fresh.test_client().get("/api/whats-new").status_code == 404


def test_disabled_env_hides_tab_in_rendered_index(client, monkeypatch):
    monkeypatch.setenv("ALPACA_WHATS_NEW_ENABLED", "0")
    resp = client.get("/")
    assert resp.status_code == 200
    html = resp.get_data(as_text=True)
    assert 'id="tab-btn-whats-new"' not in html
    assert 'data-sheet-tab="whats-new"' not in html
    assert "whats_new.js" not in html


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
# Timestamp parsing
# ---------------------------------------------------------------------------


def test_parse_iso_timestamp_handles_z_suffix_and_naive_stamps():
    parsed = whats_new._parse_iso_timestamp("2026-11-20T10:11:12.000Z")
    assert parsed is not None
    assert parsed.tzinfo is not None
    assert parsed.year == 2026 and parsed.month == 11 and parsed.day == 20
    naive = whats_new._parse_iso_timestamp("2026-11-20T10:11:12")
    assert naive is not None and naive.tzinfo is not None
    assert whats_new._parse_iso_timestamp("") is None
    assert whats_new._parse_iso_timestamp("not-a-date") is None
    assert whats_new._parse_iso_timestamp(None) is None


# ---------------------------------------------------------------------------
# Benchmarks section (real all_benchmarks_latest.json shape)
# ---------------------------------------------------------------------------


def _bench_result(
    model: str,
    timestamp: str,
    run_id: str,
    overall_score: float,
    coding: tuple[int, int],
    reasoning: tuple[int, int],
    avg_tps: float,
) -> dict:
    return {
        "model": model,
        "timestamp": timestamp,
        "run_id": run_id,
        "provenance": {"source": "proxy"},
        "overall_score": overall_score,
        "overall_letter": "A" if overall_score >= 90 else "B",
        "group_scores": {},
        "category_coding": {
            "tests_run": coding[0],
            "tests_passed": coding[1],
            "score": 90,
            "letter": "A",
            "stars": 5,
            "tests": [],
        },
        "category_reasoning": {
            "tests_run": reasoning[0],
            "tests_passed": reasoning[1],
            "score": 90,
            "letter": "A",
            "stars": 5,
            "tests": [],
        },
        "performance_metrics": {
            "avg_tps": avg_tps,
            "avg_ttft_ms": 120.0,
            "peak_vram_mb": 6500,
            "vram_total_mb": 8188,
            "last_run": timestamp,
        },
    }


def _bench_aggregate(generated_at: str, run_id: str, results: list[dict]) -> dict:
    return {
        "benchmark_version": 2,
        "generated_at": generated_at,
        "benchmark_type": "general",
        "benchmark_mode": "proxy",
        "models_tested": len(results),
        "run_id": run_id,
        "provenance": {"source": "proxy"},
        "results": results,
    }


def test_benchmarks_section_uses_overall_score_and_previous_run_delta(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    data_dir = tmp_path / "data" / "llm_benchmarks"
    data_dir.mkdir(parents=True, exist_ok=True)
    models_dir = data_dir / "models"
    models_dir.mkdir(exist_ok=True)

    qwen = "qwen3.6-35b-a3b:q4_k_m"
    run_one = _bench_aggregate(
        "2026-11-01T12:00:00",
        "run-20261101",
        [
            _bench_result(qwen, "2026-11-01T11:58:00", "run-20261101", 80.0, (4, 4), (6, 4), 30.0),
            _bench_result("llama3.1:8b", "2026-11-01T11:59:00", "run-20261101", 70.0, (4, 3), (6, 4), 20.0),
        ],
    )
    run_two = _bench_aggregate(
        "2026-11-15T13:00:00",
        "run-20261115",
        [
            _bench_result(qwen, "2026-11-15T12:58:00", "run-20261115", 90.0, (4, 4), (6, 5), 25.0),
            _bench_result("llama3.1:8b", "2026-11-15T12:59:00", "run-20261115", 75.0, (4, 4), (6, 4), 22.0),
        ],
    )
    (data_dir / "benchmarks_20261101_120000_direct.json").write_text(json.dumps(run_one), encoding="utf-8")
    (data_dir / "benchmarks_20261115_130000_direct.json").write_text(json.dumps(run_two), encoding="utf-8")
    # Same newest run duplicated in the per-model file: must dedupe by run_id.
    (models_dir / "general_qwen3_6_35b_a3b_q4_k_m.json").write_text(json.dumps(run_two["results"][0]), encoding="utf-8")

    monkeypatch.setattr(benchmark, "RESULTS_DIR", data_dir)
    monkeypatch.setattr(benchmark, "MODELS_DIR", models_dir)

    section = whats_new._build_benchmarks_section()
    assert section["error"] is None
    general = [s for s in section["suites"] if s["type"] == "general"]
    assert len(general) == 1
    suite = general[0]
    assert suite["run_date"] == "2026-11-15T12:59:00"
    top = suite["top_models"]
    assert len(top) == 2
    assert top[0]["model"] == qwen
    assert top[0]["score"] == 90.0
    assert top[0]["letter"] == "A"
    assert top[0]["delta"] == pytest.approx(10.0)
    # Derived from category tests_passed/tests_run: (4 + 5) / (4 + 6) * 100.
    assert top[0]["pass_rate"] == pytest.approx(90.0)
    assert top[0]["tokens_per_sec"] == 25.0
    assert top[1]["delta"] == pytest.approx(5.0)


# ---------------------------------------------------------------------------
# Provider seen map
# ---------------------------------------------------------------------------


async def _fake_fetch(configured):
    return (
        [
            {
                "id": "openrouter:already-seen-model",
                "provider": "openrouter",
                "free": True,
                "context_length": 32768,
                "description": "Old model.",
            },
            {
                "id": "openrouter:brand-new-model",
                "provider": "openrouter",
                "free": True,
                "context_length": 131072,
                "description": "A brand new free model.",
            },
        ],
        {},
    )


async def _failing_fetch(configured):
    return [], {"provider:openrouter": "boom"}


def test_provider_diff_reports_only_unseen_models(monkeypatch, tmp_path):
    monkeypatch.setenv("ALPACA_WHATS_NEW_CACHE_DIR", str(tmp_path / "whats_new"))
    monkeypatch.setattr(whats_new, "_fetch_provider_candidates", _fake_fetch)
    monkeypatch.setattr(whats_new, "_tracker_new_entries", lambda: [])

    section, errors = whats_new._build_provider_models({"openrouter:already-seen-model": "2026-08-01T00:00:00"}, False)
    assert errors == {}
    assert [m["id"] for m in section["new"]] == ["openrouter:brand-new-model"]
    assert set(section["seen"]) == {"openrouter:already-seen-model", "openrouter:brand-new-model"}
    assert section["baseline"] is False
    assert section["watching"] == 2
    assert section["note"] == ""


def test_baseline_refresh_records_providers_but_lists_only_local(monkeypatch, tmp_path):
    monkeypatch.setenv("ALPACA_WHATS_NEW_CACHE_DIR", str(tmp_path / "whats_new"))
    monkeypatch.setattr(whats_new, "_fetch_provider_candidates", _fake_fetch)
    monkeypatch.setattr(
        whats_new,
        "_tracker_new_entries",
        lambda: [
            {
                "id": "tinyllama:latest",
                "label": "tinyllama",
                "source": "local",
                "is_online": False,
                "first_seen_at": "2026-11-01T00:00:00",
            }
        ],
    )

    section, errors = whats_new._build_provider_models({}, True)
    assert errors == {}
    assert [m["id"] for m in section["new"]] == ["tinyllama:latest"]
    assert set(section["seen"]) == {
        "openrouter:already-seen-model",
        "openrouter:brand-new-model",
        "tinyllama:latest",
    }
    assert section["baseline"] is True
    assert section["watching"] == 2
    assert section["note"] == "Watching 2 provider models; new ones will appear here."


def test_seen_map_baseline_then_new_id_on_second_refresh(monkeypatch, tmp_path):
    monkeypatch.setenv("ALPACA_WHATS_NEW_CACHE_DIR", str(tmp_path / "whats_new"))
    monkeypatch.setattr(
        whats_new, "_build_benchmarks_section", lambda: {"generated_at": None, "suites": [], "error": None}
    )
    monkeypatch.setattr(whats_new, "_build_hf_section", lambda: {"picks": [], "error": None})
    monkeypatch.setattr(
        whats_new,
        "_tracker_new_entries",
        lambda: [
            {
                "id": "tinyllama:latest",
                "source": "local",
                "is_online": False,
                "first_seen_at": "2026-11-01T00:00:00",
            }
        ],
    )

    candidates_first = [
        {"id": "openrouter:alpha", "provider": "openrouter", "free": True, "context_length": 8192, "description": "Alpha."},
        {"id": "openrouter:beta", "provider": "openrouter", "free": False, "context_length": 4096, "description": "Beta."},
    ]

    async def _fetch_first(configured):
        return list(candidates_first), {}

    monkeypatch.setattr(whats_new, "_fetch_provider_candidates", _fetch_first)
    baseline = whats_new._refresh_once()
    provider = baseline["provider_models"]
    assert provider["baseline"] is True
    assert [m["id"] for m in provider["new"]] == ["tinyllama:latest"]
    assert set(provider["seen"]) == {"openrouter:alpha", "openrouter:beta", "tinyllama:latest"}
    assert provider["note"] == "Watching 2 provider models; new ones will appear here."

    candidates_second = [
        *candidates_first,
        {
            "id": "openrouter:gamma",
            "provider": "openrouter",
            "free": True,
            "context_length": 131072,
            "description": "Gamma.",
        },
    ]

    async def _fetch_second(configured):
        return list(candidates_second), {}

    monkeypatch.setattr(whats_new, "_fetch_provider_candidates", _fetch_second)
    second = whats_new._refresh_once()
    provider_two = second["provider_models"]
    assert provider_two["baseline"] is False
    assert provider_two["note"] == ""
    assert [m["id"] for m in provider_two["new"]] == ["openrouter:gamma"]
    gamma = provider_two["new"][0]
    assert gamma["first_seen_at"] >= baseline["generated_at"]
    assert set(provider_two["seen"]) == {
        "openrouter:alpha",
        "openrouter:beta",
        "openrouter:gamma",
        "tinyllama:latest",
    }


def test_provider_failure_goes_into_errors_without_raising(monkeypatch, tmp_path):
    monkeypatch.setenv("ALPACA_WHATS_NEW_CACHE_DIR", str(tmp_path / "whats_new"))
    monkeypatch.setattr(whats_new, "_fetch_provider_candidates", _failing_fetch)
    monkeypatch.setattr(whats_new, "_tracker_new_entries", lambda: [])

    section, errors = whats_new._build_provider_models({}, False)
    assert section["new"] == []
    assert errors.get("provider:openrouter") == "boom"


# ---------------------------------------------------------------------------
# Hugging Face fit classification (real HF list + blob shapes)
# ---------------------------------------------------------------------------


def _hf_repo(
    repo_id: str,
    *,
    downloads: float,
    likes: float,
    created_iso: str,
    pipeline_tag: str = "text-generation",
    filename: str | None = None,
) -> dict:
    """One HF /api/models list entry: ISO createdAt, no sibling sizes."""
    entry: dict = {
        "id": repo_id,
        "likes": likes,
        "downloads": downloads,
        "tags": ["gguf", pipeline_tag],
        "createdAt": created_iso,
        "pipeline_tag": pipeline_tag,
    }
    if filename:
        # full=true lists siblings with filenames only, never sizes.
        entry["siblings"] = [{"rfilename": filename}]
    return entry


def _hf_list_entries() -> list[dict]:
    return [
        _hf_repo(
            "org/tiny-7b-small",
            downloads=100,
            likes=20,
            created_iso=_recent_iso(1),
            filename="tiny-7b-small-Q4_K_M.gguf",
        ),
        _hf_repo(
            "org/qwen3.6-35b-a3b",
            downloads=60,
            likes=10,
            created_iso=_recent_iso(2),
            filename="Qwen3.6-35B-A3B.Q4_K_M.gguf",
        ),
        _hf_repo(
            "org/huge-70b",
            downloads=300,
            likes=50,
            created_iso=_recent_iso(0),
            filename="huge-70b-Q4_K_M.gguf",
        ),
        _hf_repo("org/old-model", downloads=200, likes=80, created_iso=_recent_iso(200)),
        _hf_repo(
            "org/audio-model",
            downloads=500,
            likes=90,
            created_iso=_recent_iso(0),
            pipeline_tag="text-to-audio",
        ),
    ]


async def _fake_hf_query(params, headers):
    assert params.get("filter") == "gguf"
    assert params.get("full") == "true"
    return _hf_list_entries()


async def _fake_repo_sizes(repo_ids):
    return {
        "org/tiny-7b-small": {"filename": "tiny-7b-small-Q4_K_M.gguf", "size_bytes": 4.0e9},
        "org/qwen3.6-35b-a3b": {"filename": "Qwen3.6-35B-A3B.Q4_K_M.gguf", "size_bytes": 12.0e9},
        "org/huge-70b": {"filename": "huge-70b-Q4_K_M.gguf", "size_bytes": 40.0e9},
    }


async def _empty_repo_sizes(repo_ids):
    return {}


def test_hf_section_filters_fits_and_marks_installed(monkeypatch, tmp_path):
    monkeypatch.setenv("ALPACA_WHATS_NEW_CACHE_DIR", str(tmp_path / "whats_new"))
    monkeypatch.setenv("ALPACA_WHATS_NEW_VRAM_GB", "8")
    monkeypatch.setenv("ALPACA_WHATS_NEW_RAM_GB", "16")
    monkeypatch.setattr(whats_new, "_hf_query", _fake_hf_query)
    monkeypatch.setattr(whats_new, "_fetch_repo_sizes", _fake_repo_sizes)
    monkeypatch.setattr(whats_new, "_installed_ids", lambda: {"qwen3.6-35b-a3b:q4_k_m"})

    picks = asyncio.run(whats_new._fetch_hf_candidates())
    repos = [p["repo"] for p in picks]
    # 40 GB never fits 8 GB VRAM + 16 GB RAM; old and non-LLM repos are skipped.
    assert "org/huge-70b" not in repos
    assert "org/old-model" not in repos
    assert "org/audio-model" not in repos
    assert len(picks) == 2

    tiny = next(p for p in picks if p["repo"] == "org/tiny-7b-small")
    assert tiny["fits"] == "fits_gpu"
    assert tiny["installed"] is False
    assert tiny["pull_model"] == "hf://org/tiny-7b-small/tiny-7b-small-Q4_K_M.gguf"

    qwen = next(p for p in picks if p["repo"] == "org/qwen3.6-35b-a3b")
    assert qwen["fits"] == "fits_cpu_offload"
    # Tracker id qwen3.6-35b-a3b:q4_k_m matches the GGUF filename stem.
    assert qwen["installed"] is True
    assert qwen["pull_model"] == "hf://org/qwen3.6-35b-a3b/Qwen3.6-35B-A3B.Q4_K_M.gguf"


def test_hf_section_falls_back_to_param_count_size(monkeypatch, tmp_path):
    monkeypatch.setenv("ALPACA_WHATS_NEW_CACHE_DIR", str(tmp_path / "whats_new"))
    monkeypatch.setenv("ALPACA_WHATS_NEW_VRAM_GB", "8")
    monkeypatch.setenv("ALPACA_WHATS_NEW_RAM_GB", "16")
    monkeypatch.setattr(whats_new, "_hf_query", _fake_hf_query)
    monkeypatch.setattr(whats_new, "_fetch_repo_sizes", _empty_repo_sizes)
    monkeypatch.setattr(whats_new, "_installed_ids", lambda: set())

    picks = asyncio.run(whats_new._fetch_hf_candidates())
    tiny = [p for p in picks if p["repo"] == "org/tiny-7b-small"]
    assert tiny
    assert tiny[0]["size_gb"] == pytest.approx(7.0 * 0.6, abs=0.1)
    assert tiny[0]["fits"] == "fits_gpu"
    # The filename still comes from the list payload siblings (full=true).
    assert tiny[0]["pull_model"] == "hf://org/tiny-7b-small/tiny-7b-small-Q4_K_M.gguf"


def test_quant_pick_prefers_root_model_over_nested_draft_head():
    siblings = [
        {"rfilename": "DFlash2/GLM-5.3-Flash-DFlash2-Q4_K_M.gguf", "size": 0.6e9},
        {"rfilename": "GLM-5.3-Flash-Maya-Q4_K_M.gguf", "size": 12.0e9},
        {"rfilename": "mmproj-F16.gguf", "size": 0.9e9},
    ]
    selected = whats_new._select_quant_file(siblings)
    assert selected is not None
    assert selected["filename"] == "GLM-5.3-Flash-Maya-Q4_K_M.gguf"
    assert selected["size_bytes"] == pytest.approx(12.0e9)
    assert selected["size_estimated"] is False
    assert whats_new._pick_quant_filename(siblings) == "GLM-5.3-Flash-Maya-Q4_K_M.gguf"


def test_quant_pick_sums_split_shards_and_pulls_first_part():
    siblings = [
        {"rfilename": "Mega-Model-Q4_K_M-00002-of-00003.gguf", "size": 5.0e9},
        {"rfilename": "Mega-Model-Q4_K_M-00003-of-00003.gguf", "size": 5.0e9},
        {"rfilename": "Mega-Model-Q4_K_M-00001-of-00003.gguf", "size": 5.0e9},
    ]
    selected = whats_new._select_quant_file(siblings)
    assert selected is not None
    assert selected["filename"] == "Mega-Model-Q4_K_M-00001-of-00003.gguf"
    assert selected["size_bytes"] == pytest.approx(15.0e9)
    assert selected["size_estimated"] is False


def test_hf_pick_without_quant_file_has_no_pull_and_estimated_size(monkeypatch, tmp_path):
    monkeypatch.setenv("ALPACA_WHATS_NEW_CACHE_DIR", str(tmp_path / "whats_new"))
    monkeypatch.setenv("ALPACA_WHATS_NEW_VRAM_GB", "8")
    monkeypatch.setenv("ALPACA_WHATS_NEW_RAM_GB", "16")

    async def _only_unmatched_repo(_params, _headers):
        return [
            _hf_repo(
                "turintech/gemma-4-E2B-it-Artemis-GGUF",
                downloads=90,
                likes=12,
                created_iso=_recent_iso(1),
                filename="README.md",
            )
        ]

    monkeypatch.setattr(whats_new, "_hf_query", _only_unmatched_repo)
    monkeypatch.setattr(whats_new, "_fetch_repo_sizes", _empty_repo_sizes)
    monkeypatch.setattr(whats_new, "_installed_ids", lambda: set())

    picks = asyncio.run(whats_new._fetch_hf_candidates())
    assert len(picks) == 1
    pick = picks[0]
    # No Q4_K_M file in the repo: never offer a pull with an empty filename.
    assert pick["filename"] == ""
    assert pick["pull_model"] is None
    assert pick["size_estimated"] is True
    assert pick["size_gb"] == pytest.approx(2.0 * 0.6, abs=0.1)


def test_installed_match_uses_normalized_keys():
    keys = {whats_new._normalize_model_key("qwen3.6-35b-a3b:q4_k_m")}
    assert whats_new._is_installed("org/Qwen3.6-35B-A3B-GGUF", "Qwen3.6-35B-A3B.Q4_K_M.gguf", keys)
    assert not whats_new._is_installed("org/other-model", "other-model.Q4_K_M.gguf", keys)
    assert not whats_new._is_installed("org/qwen3.6-35b-a3b", "", keys)


def test_classify_fit_boundaries_at_eight_gb():
    assert whats_new._classify_fit(4.0, 8.0, 16.0) == "fits_gpu"
    assert whats_new._classify_fit(6.8, 8.0, 16.0) == "fits_gpu"
    assert whats_new._classify_fit(12.0, 8.0, 16.0) == "fits_cpu_offload"
    assert whats_new._classify_fit(16.0, 8.0, 16.0) == "fits_cpu_offload"
    assert whats_new._classify_fit(40.0, 8.0, 16.0) == "drop"
    assert whats_new._classify_fit(0.0, 8.0, 16.0) == "drop"


async def _hf_error(_params, _headers):
    raise RuntimeError("huggingface down")


def test_hf_section_records_error_without_raising(monkeypatch, tmp_path):
    monkeypatch.setenv("ALPACA_WHATS_NEW_CACHE_DIR", str(tmp_path / "whats_new"))
    monkeypatch.setattr(whats_new, "_hf_query", _hf_error)

    section = whats_new._build_hf_section()
    assert section["picks"] == []
    assert "huggingface" in str(section["error"])


class _FakeResponse:
    def __init__(self, status_code: int, payload):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        return self._payload


class _FakeAsyncClient:
    def __init__(self, response: _FakeResponse, **_kwargs):
        self._response = response

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def get(self, url, params=None, headers=None):
        return self._response


def test_hf_query_accepts_a_list_payload(monkeypatch):
    payload = [{"id": "org/repo", "createdAt": "2026-11-20T10:11:12.000Z"}]
    monkeypatch.setattr(
        whats_new.httpx, "AsyncClient", lambda *a, **k: _FakeAsyncClient(_FakeResponse(200, payload))
    )
    repos = asyncio.run(whats_new._hf_query({"filter": "gguf"}, {}))
    assert repos == payload


def test_hf_query_rejects_a_dict_payload(monkeypatch):
    monkeypatch.setattr(
        whats_new.httpx, "AsyncClient", lambda *a, **k: _FakeAsyncClient(_FakeResponse(200, {"models": []}))
    )
    with pytest.raises(RuntimeError):
        asyncio.run(whats_new._hf_query({"filter": "gguf"}, {}))


def test_hf_query_raises_on_http_error(monkeypatch):
    monkeypatch.setattr(
        whats_new.httpx, "AsyncClient", lambda *a, **k: _FakeAsyncClient(_FakeResponse(429, {"error": "rate"}))
    )
    with pytest.raises(RuntimeError):
        asyncio.run(whats_new._hf_query({"filter": "gguf"}, {}))


# ---------------------------------------------------------------------------
# Hardware budget
# ---------------------------------------------------------------------------


def test_hardware_budget_env_overrides_win(monkeypatch):
    monkeypatch.setenv("ALPACA_WHATS_NEW_VRAM_GB", "8")
    monkeypatch.setenv("ALPACA_WHATS_NEW_RAM_GB", "16")
    budget = whats_new._hardware_budget()
    assert budget == {"vram_total_gb": 8.0, "ram_gb": 16.0}


def test_hardware_budget_defaults_to_eight_gb_vram(monkeypatch):
    monkeypatch.delenv("ALPACA_WHATS_NEW_VRAM_GB", raising=False)
    monkeypatch.delenv("ALPACA_WHATS_NEW_RAM_GB", raising=False)
    monkeypatch.setattr(whats_new, "_probe_proxy_hardware", lambda: None)
    monkeypatch.setattr(whats_new, "_resolve_system_ram_gb", lambda: 0.0)
    budget = whats_new._hardware_budget()
    assert budget["vram_total_gb"] == 8.0
    assert budget["ram_gb"] == 32.0


def test_hardware_budget_prefers_proxy_probe(monkeypatch):
    monkeypatch.delenv("ALPACA_WHATS_NEW_VRAM_GB", raising=False)
    monkeypatch.delenv("ALPACA_WHATS_NEW_RAM_GB", raising=False)
    monkeypatch.setattr(whats_new, "_probe_proxy_hardware", lambda: (8.0, 64.0))
    budget = whats_new._hardware_budget()
    assert budget == {"vram_total_gb": 8.0, "ram_gb": 64.0}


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


def test_index_styles_pull_buttons_and_mobile_overflow():
    html = (ROOT / "web" / "templates" / "index.html").read_text(encoding="utf-8")
    assert ".whats-new-pull-btn" in html
    assert "overflow-x: hidden" in html


def test_whats_new_js_offers_choose_a_file_without_a_pull_model():
    js = (ROOT / "web" / "static" / "js" / "whats_new.js").read_text(encoding="utf-8")
    assert "Choose a file" in js
    assert "size_estimated" in js


def test_dashboard_switch_tab_handles_whats_new():
    js = (ROOT / "web" / "static" / "js" / "dashboard.js").read_text(encoding="utf-8")
    assert "switchTab('whats-new')" in js
