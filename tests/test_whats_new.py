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
import shutil
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from flask import Flask

from web import whats_new
from web.app import app, benchmark, multistep_benchmark, shared_llm_benchmark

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


def _category(tests_run: int, tests_passed: int, tps: float = 0.0) -> dict:
    return {
        "tests_run": tests_run,
        "tests_passed": tests_passed,
        "score": 80,
        "letter": "B",
        "stars": 4,
        "avg_tokens_per_sec": tps,
        "avg_ttft_ms": 120.0,
        "avg_tokens_generated": 200.0,
        "tests": [],
    }


def _general_result(
    model: str,
    run_id: str,
    coding: tuple[int, int, float],
    reasoning: tuple[int, int, float],
    overall_score: float | None,
    timestamp: str,
    test_ids: list[str] | None = None,
) -> dict:
    return {
        "model": model,
        "timestamp": timestamp,
        "run_id": run_id,
        "provenance": {"source": "proxy", "limits": {"groups": [], "test_ids": test_ids or []}},
        "overall_score": overall_score,
        "overall_letter": "A" if (overall_score or 0) >= 90 else "B",
        "group_scores": {},
        "category_coding": _category(coding[0], coding[1], coding[2]),
        "category_reasoning": _category(reasoning[0], reasoning[1], reasoning[2]),
        "performance_metrics": {"avg_tps": 0.0, "avg_ttft_ms": 120.0, "last_run": timestamp},
    }


def _general_aggregate(generated_at: str, run_id: str, results: list[dict], mode: str = "all") -> dict:
    return {
        "benchmark_version": "3.0.0",
        "generated_at": generated_at,
        "benchmark_type": "proxy",
        "benchmark_mode": mode,
        "models_tested": len(results),
        "run_id": run_id,
        "provenance": {"source": "alpaca", "limits": {"mode": mode, "groups": [], "test_ids": []}},
        "results": results,
    }


def _general_per_model(model: str, generated_at: str, entry: dict) -> dict:
    return {
        "benchmark_version": "3.0.0",
        "generated_at": generated_at,
        "benchmark_type": "proxy",
        "benchmark_mode": "all",
        "models_tested": 1,
        "per_model": True,
        "model": model,
        "run_id": entry.get("run_id"),
        "provenance": entry.get("provenance"),
        "results": [entry],
        "last_updated": generated_at,
        "first_generated_at": "2026-10-01T08:00:00",
    }


def _tasks(*rows: tuple[bool, float, int]) -> list[dict]:
    return [
        {"success": success, "latency": latency, "tokens_generated": tokens}
        for success, latency, tokens in rows
    ]


def _suite_run(generated_at: str, run_id: str, models: list[dict]) -> dict:
    return {
        "benchmark_version": "SharedLLM-v3",
        "generated_at": generated_at,
        "benchmark_type": "proxy",
        "models_tested": len(models),
        "run_id": run_id,
        "results": models,
    }


def _dashboard_rows(kind: str, entries: list[dict]) -> list[dict]:
    """Run the shipped dashboard row helpers so scores cannot drift."""
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js required to compare against the dashboard helpers")
    js = (ROOT / "web" / "static" / "js" / "dashboard.js").read_text(encoding="utf-8")
    start = js.index("    function computeGeneralRow(m) {")
    end = js.index("    function bindLeaderboardSorts(")
    helpers = js[start:end]
    script = (
        "const input = JSON.parse(process.argv[1]);\n"
        + helpers
        + "\nconst row = input.kind === 'general' ? computeGeneralRow : computeSharedRow;"
        + "\nprocess.stdout.write(JSON.stringify(input.entries.map(row)));"
    )
    result = subprocess.run(
        [node, "-e", script, json.dumps({"kind": kind, "entries": entries})],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    rows = json.loads(result.stdout)
    assert isinstance(rows, list)
    return rows


def test_general_benchmarks_match_dashboard_rows_and_skip_partial_runs(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    data_dir = tmp_path / "data" / "llm_benchmarks"
    models_dir = data_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    qwen = "qwen3.6-35b-a3b:q4_k_m"
    kat = "kat-coder:q4_k_m"
    ornith = "ornith:35b-q4_K_M"
    old_qwen = _general_result(qwen, "run-old", (10, 6, 10.0), (10, 6, 10.0), 60.0, "2026-11-01T11:58:00")
    old_kat = _general_result(kat, "run-old", (10, 5, 0.0), (10, 5, 0.0), 50.0, "2026-11-01T11:59:00")
    current_qwen = _general_result(qwen, "run-current", (10, 9, 30.0), (10, 7, 50.0), 80.0, "2026-11-15T12:58:00")
    current_kat = _general_result(kat, "run-current", (10, 9, 20.0), (10, 9, 20.0), 90.0, "2026-11-15T12:59:00")
    current_ornith = _general_result(ornith, "run-current", (10, 8, 0.0), (10, 9, 0.0), 82.0, "2026-11-15T13:00:00")

    old_run = _general_aggregate("2026-11-01T12:00:00", "run-old", [old_qwen, old_kat])
    current_run = _general_aggregate("2026-11-15T13:01:00", "run-current", [current_qwen, current_kat])
    # A newer quick run has perfect partial scores. The dashboard does not let it
    # replace the per-model result, and the leaderboard must not show it either.
    quick_run = _general_aggregate(
        "2026-11-20T09:00:00",
        "run-quick",
        [
            _general_result(qwen, "run-quick", (1, 1, 0.0), (0, 0, 0.0), 100.0, "2026-11-20T08:59:00", ["logic_knights"]),
            _general_result("quick-only:7b", "run-quick", (1, 1, 0.0), (0, 0, 0.0), 100.0, "2026-11-20T09:00:00", ["logic_knights"]),
        ],
        mode="quick",
    )
    partial = _general_result("test-model", "run-partial", (1, 1, 0.0), (0, 0, 0.0), None, "2026-11-20T10:00:00", ["bash_csv_sums"])
    partial_run = _general_aggregate("2026-11-20T10:00:00", "run-partial", [partial])
    (data_dir / "benchmarks_20261101_120000_proxy.json").write_text(json.dumps(old_run), encoding="utf-8")
    (data_dir / "benchmarks_20261115_130100_proxy.json").write_text(json.dumps(current_run), encoding="utf-8")
    (data_dir / "benchmarks_20261120_090000_proxy.json").write_text(json.dumps(quick_run), encoding="utf-8")
    (data_dir / "benchmarks_20261120_100000_proxy.json").write_text(json.dumps(partial_run), encoding="utf-8")
    (models_dir / "general_qwen3_6_35b_a3b_q4_k_m.json").write_text(
        json.dumps(_general_per_model(qwen, "2026-11-15T12:58:00", current_qwen)), encoding="utf-8"
    )
    (models_dir / "general_ornith_35b_q4_k_m.json").write_text(
        json.dumps(_general_per_model(ornith, "2026-11-15T13:00:00", current_ornith)), encoding="utf-8"
    )

    monkeypatch.setattr(benchmark, "RESULTS_DIR", data_dir)
    monkeypatch.setattr(benchmark, "MODELS_DIR", models_dir)

    section = whats_new._build_benchmarks_section()
    suite = next(s for s in section["suites"] if s["type"] == "general")
    top = suite["top_models"]
    assert [row["model"] for row in top] == [kat, ornith, qwen]
    assert "quick-only:7b" not in [row["model"] for row in top]
    assert "test-model" not in [row["model"] for row in top]
    # The latest run date comes from run snapshots, not per-model writes.
    assert suite["run_date"] == "2026-11-15T13:01:00"

    expected = _dashboard_rows("general", [current_kat, current_ornith, current_qwen])
    expected.sort(key=lambda row: (-row["score"], -row["success"], row["model"]))
    assert [(row["model"], row["score"]) for row in top] == [(row["model"], row["score"]) for row in expected]
    by_model = {row["model"]: row for row in expected}
    for row in top:
        assert row["pass_rate"] == pytest.approx(by_model[row["model"]]["success"], abs=0.1)
    qwen_row = next(row for row in top if row["model"] == qwen)
    assert qwen_row["tokens_per_sec"] == pytest.approx(by_model[qwen]["tps"])
    # Delta is against the previous What's New refresh, so a first build has none.
    assert qwen_row["delta"] is None
    ornith_row = next(row for row in top if row["model"] == ornith)
    assert ornith_row["tokens_per_sec"] is None
    assert ornith_row["delta"] is None


def _accumulated_general_per_model(model: str, generated_at: str, tests_run: int, tests_passed: int) -> dict:
    """Real per-model file shape: merged category stats, no overall_score/timestamp."""
    entry = {
        "model": model,
        "run_id": f"pm-{model}",
        "category_coding": _category(tests_run, tests_passed),
    }
    return _general_per_model(model, generated_at, entry)


def _shared_per_model(model: str, generated_at: str, tasks: list[dict]) -> dict:
    """Real SharedLLM per-model file shape: a single merged result, no timestamp."""
    return {
        "benchmark_version": "SharedLLM-v3",
        "generated_at": generated_at,
        "benchmark_type": "proxy",
        "models_tested": 1,
        "per_model": True,
        "model": model,
        "run_id": f"pm-{model}",
        "results": [{"model": model, "run_id": f"pm-{model}", "tasks": tasks}],
    }


def test_per_model_files_are_authoritative_over_later_run_snapshots(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    general_dir = tmp_path / "data" / "llm_benchmarks"
    general_models = general_dir / "models"
    general_models.mkdir(parents=True, exist_ok=True)
    shared_dir = tmp_path / "data" / "shared_llm_benchmarks"
    shared_models = shared_dir / "models"
    shared_models.mkdir(parents=True, exist_ok=True)

    kat = "kat-coder:q4_k_m"
    # Accumulated record: 142 tests run, 119 passed (about 84%), written on the 10th.
    (general_models / "general_kat_coder_q4_k_m.json").write_text(
        json.dumps(_accumulated_general_per_model(kat, "2026-11-10T09:00:00", 142, 119)),
        encoding="utf-8",
    )
    # A later 10/10 snapshot must not replace the authoritative per-model row.
    perfect_snapshot = _general_result(
        kat, "run-perfect", (10, 10, 0.0), (0, 0, 0.0), 100.0, "2026-11-20T09:00:00"
    )
    (general_dir / "benchmarks_20261120_090000_proxy.json").write_text(
        json.dumps(_general_aggregate("2026-11-20T09:00:00", "run-perfect", [perfect_snapshot])),
        encoding="utf-8",
    )

    raven = "raven-a"
    (shared_models / "shared_raven_a.json").write_text(
        json.dumps(
            _shared_per_model(raven, "2026-11-10T10:00:00", _tasks((True, 100.0, 10), (False, 200.0, 0), (True, 300.0, 20), (True, 100.0, 10), (True, 100.0, 10)))
        ),
        encoding="utf-8",
    )
    perfect_raven = {
        "model": raven,
        "run_id": "shared-perfect",
        "timestamp": "2026-11-20T10:00:00",
        "tasks": _tasks(*[(True, 100.0, 10)] * 10),
    }
    (shared_dir / "shared_llm_benchmarks_20261120_100000_proxy.json").write_text(
        json.dumps(_suite_run("2026-11-20T10:00:00", "shared-perfect", [perfect_raven])), encoding="utf-8"
    )

    monkeypatch.setattr(benchmark, "RESULTS_DIR", general_dir)
    monkeypatch.setattr(benchmark, "MODELS_DIR", general_models)
    monkeypatch.setattr(shared_llm_benchmark, "RESULTS_DIR", shared_dir)
    monkeypatch.setattr(shared_llm_benchmark, "MODELS_DIR", shared_models)

    section = whats_new._build_benchmarks_section()
    general = next(s for s in section["suites"] if s["type"] == "general")
    kat_row = general["top_models"][0]
    assert kat_row["model"] == kat
    assert kat_row["score"] == 67
    assert kat_row["pass_rate"] == pytest.approx(83.8)
    assert general["run_date"] == "2026-11-20T09:00:00"

    shared = next(s for s in section["suites"] if s["type"] == "shared_llm")
    raven_row = shared["top_models"][0]
    assert raven_row["model"] == raven
    assert raven_row["score"] == 80
    assert raven_row["pass_rate"] == pytest.approx(80.0)
    assert shared["run_date"] == "2026-11-20T10:00:00"


def test_delta_is_since_previous_refresh_and_ignores_empty_runs(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ALPACA_WHATS_NEW_CACHE_DIR", str(tmp_path / "whats_new"))
    data_dir = tmp_path / "data" / "llm_benchmarks"
    models_dir = data_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    alpha = "alpha:q4_k_m"
    beta = "beta:q4_k_m"
    (data_dir / "benchmarks_20261110_090000_proxy.json").write_text(
        json.dumps(
            _general_aggregate(
                "2026-11-10T09:00:00",
                "run-alpha",
                [_general_result(alpha, "run-alpha", (10, 8, 0.0), (0, 0, 0.0), 64.0, "2026-11-10T09:00:00")],
            )
        ),
        encoding="utf-8",
    )
    (models_dir / "general_alpha_q4_k_m.json").write_text(
        json.dumps(_accumulated_general_per_model(alpha, "2026-11-10T09:00:00", 142, 119)), encoding="utf-8"
    )
    # An empty per-model result must not become a zero baseline.
    (models_dir / "general_beta_q4_k_m.json").write_text(
        json.dumps(_accumulated_general_per_model(beta, "2026-11-11T09:00:00", 0, 0)), encoding="utf-8"
    )

    monkeypatch.setattr(benchmark, "RESULTS_DIR", data_dir)
    monkeypatch.setattr(benchmark, "MODELS_DIR", models_dir)
    monkeypatch.setattr(whats_new, "_build_hf_section", lambda: {"picks": [], "error": None})
    monkeypatch.setattr(whats_new, "_tracker_new_entries", lambda: [])

    async def _no_candidates(configured):
        return [], {}

    monkeypatch.setattr(whats_new, "_fetch_provider_candidates", _no_candidates)

    first = whats_new._refresh_once()
    first_suite = next(s for s in first["benchmarks"]["suites"] if s["type"] == "general")
    first_row = next(row for row in first_suite["top_models"] if row["model"] == alpha)
    assert first_row["score"] == 67
    assert first_row["delta"] is None
    assert first["benchmarks"]["scores"]["general"] == {alpha: 67}

    # Second refresh: alpha improved in its per-model file, beta gains its first
    # real score. Alpha's delta tracks the stored 67; beta has no baseline.
    (models_dir / "general_alpha_q4_k_m.json").write_text(
        json.dumps(_accumulated_general_per_model(alpha, "2026-11-25T09:00:00", 142, 135)), encoding="utf-8"
    )
    (models_dir / "general_beta_q4_k_m.json").write_text(
        json.dumps(_accumulated_general_per_model(beta, "2026-11-25T10:00:00", 100, 90)), encoding="utf-8"
    )

    second = whats_new._refresh_once()
    second_suite = next(s for s in second["benchmarks"]["suites"] if s["type"] == "general")
    rows = {row["model"]: row for row in second_suite["top_models"]}
    assert rows[alpha]["score"] == 76
    assert rows[alpha]["delta"] == 9
    assert rows[beta]["score"] == 72
    assert rows[beta]["delta"] is None
    assert second["benchmarks"]["scores"]["general"] == {alpha: 76, beta: 72}


def test_winners_fall_back_to_latest_run_that_ran_tests(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    data_dir = tmp_path / "data" / "llm_benchmarks"
    models_dir = data_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    gamma = "gamma:q4_k_m"
    epsilon = "epsilon:q4_k_m"
    zeta = "zeta:q4_k_m"
    old_gamma = _general_result(gamma, "run-gamma-old", (10, 8, 0.0), (10, 8, 0.0), 82.0, "2026-11-15T10:00:00")
    empty_gamma = _general_result(
        gamma, "run-gamma-empty", (0, 0, 0.0), (0, 0, 0.0), 0.0, "2026-11-20T10:00:00"
    )
    old_epsilon = _general_result(
        epsilon, "run-epsilon-old", (10, 9, 0.0), (10, 9, 0.0), 90.0, "2026-11-15T11:00:00"
    )
    empty_epsilon = _general_result(
        epsilon, "run-epsilon-empty", (0, 0, 0.0), (0, 0, 0.0), 0.0, "2026-11-21T11:00:00"
    )
    empty_zeta = _general_result(
        zeta, "run-zeta-empty", (0, 0, 0.0), (0, 0, 0.0), 0.0, "2026-11-22T12:00:00"
    )

    old_run = _general_aggregate("2026-11-15T11:00:00", "run-old", [old_gamma, old_epsilon])
    empty_run = _general_aggregate("2026-11-22T12:00:00", "run-empty", [empty_gamma, empty_zeta])
    (data_dir / "benchmarks_20261115_110000_proxy.json").write_text(json.dumps(old_run), encoding="utf-8")
    (data_dir / "benchmarks_20261122_120000_proxy.json").write_text(json.dumps(empty_run), encoding="utf-8")
    (models_dir / "general_epsilon_q4_k_m.json").write_text(
        json.dumps(_general_per_model(epsilon, "2026-11-21T11:00:00", empty_epsilon)), encoding="utf-8"
    )

    monkeypatch.setattr(benchmark, "RESULTS_DIR", data_dir)
    monkeypatch.setattr(benchmark, "MODELS_DIR", models_dir)

    section = whats_new._build_benchmarks_section()
    suite = next(s for s in section["suites"] if s["type"] == "general")
    rows = {row["model"]: row for row in suite["top_models"]}

    # Gamma's newest aggregate run was empty, so the older run with tests wins.
    assert rows[gamma]["score"] == 64
    assert rows[gamma]["run_date"] == "2026-11-15T10:00:00"
    # Epsilon's newest per-model file was empty, so the aggregate run with
    # tests wins instead of being shadowed by the authoritative per-model file.
    assert rows[epsilon]["score"] == 72
    assert rows[epsilon]["run_date"] == "2026-11-15T11:00:00"
    # A model whose only run is empty is not a winner at all.
    assert zeta not in rows


def test_shared_llm_and_multistep_use_task_pass_rate(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    shared_dir = tmp_path / "data" / "shared_llm_benchmarks"
    shared_models = shared_dir / "models"
    shared_models.mkdir(parents=True, exist_ok=True)
    multistep_dir = tmp_path / "data" / "multistep_benchmarks"
    multistep_models = multistep_dir / "models"
    multistep_models.mkdir(parents=True, exist_ok=True)

    old_raven = {"model": "raven-a", "timestamp": "2026-11-01T10:00:00", "run_id": "shared-old", "tasks": _tasks((True, 100.0, 10), (False, 200.0, 0))}
    current_raven = {"model": "raven-a", "timestamp": "2026-11-15T10:00:00", "run_id": "shared-current", "tasks": _tasks((True, 100.0, 10), (False, 200.0, 0), (True, 300.0, 20))}
    aggregate_current_raven = {"model": "raven-a", "timestamp": "2026-11-15T10:00:00", "run_id": "shared-current", "tasks": _tasks((True, 100.0, 10), (False, 200.0, 0))}
    (shared_dir / "shared_llm_benchmarks_20261101_100000_proxy.json").write_text(
        json.dumps(_suite_run("2026-11-01T10:00:00", "shared-old", [old_raven])), encoding="utf-8"
    )
    (shared_dir / "shared_llm_benchmarks_20261115_100000_proxy.json").write_text(
        json.dumps(_suite_run("2026-11-15T10:00:00", "shared-current", [aggregate_current_raven])), encoding="utf-8"
    )
    (shared_models / "shared_raven_a.json").write_text(
        json.dumps(
            {
                "benchmark_version": "SharedLLM-v3",
                "generated_at": "2026-11-15T10:00:00",
                "benchmark_type": "proxy",
                "models_tested": 1,
                "per_model": True,
                "model": "raven-a",
                "run_id": "shared-current",
                "provenance": {"source": "alpaca"},
                "results": [current_raven],
            }
        ),
        encoding="utf-8",
    )

    old_agent = {"model": "agent-a", "timestamp": "2026-11-01T11:00:00", "run_id": "step-old", "tasks": _tasks((True, 100.0, 10), (False, 100.0, 0), (True, 100.0, 10), (False, 100.0, 0))}
    current_agent = {"model": "agent-a", "timestamp": "2026-11-15T11:00:00", "run_id": "step-current", "tasks": _tasks((True, 100.0, 10), (True, 100.0, 0), (True, 100.0, 10), (False, 100.0, 0))}
    (multistep_dir / "multistep_benchmarks_20261101_110000_proxy.json").write_text(
        json.dumps(_suite_run("2026-11-01T11:00:00", "step-old", [old_agent])), encoding="utf-8"
    )
    (multistep_dir / "multistep_benchmarks_20261115_110000_proxy.json").write_text(
        json.dumps(_suite_run("2026-11-15T11:00:00", "step-current", [current_agent])), encoding="utf-8"
    )

    monkeypatch.setattr(shared_llm_benchmark, "RESULTS_DIR", shared_dir)
    monkeypatch.setattr(shared_llm_benchmark, "MODELS_DIR", shared_models)
    monkeypatch.setattr(multistep_benchmark, "RESULTS_DIR", multistep_dir)
    monkeypatch.setattr(multistep_benchmark, "MODELS_DIR", multistep_models)

    section = whats_new._build_benchmarks_section()
    shared = next(s for s in section["suites"] if s["type"] == "shared_llm")
    shared_top = shared["top_models"][0]
    shared_expected = _dashboard_rows("shared", [current_raven])[0]
    assert shared_top["model"] == "raven-a"
    assert shared_top["score"] == shared_expected["score"] == 67
    assert shared_top["pass_rate"] == pytest.approx(66.7)
    assert shared_top["tokens_per_sec"] is None
    assert shared_top["delta"] is None

    multistep = next(s for s in section["suites"] if s["type"] == "multistep")
    step_top = multistep["top_models"][0]
    step_expected = _dashboard_rows("shared", [current_agent])[0]
    assert step_top["model"] == "agent-a"
    assert step_top["score"] == step_expected["score"] == 75
    assert step_top["pass_rate"] == pytest.approx(75.0)
    assert step_top["delta"] is None


def test_benchmarks_section_reports_unavailable_suites(monkeypatch, tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setattr(benchmark, "RESULTS_DIR", empty)
    monkeypatch.setattr(benchmark, "MODELS_DIR", empty)
    monkeypatch.setattr(shared_llm_benchmark, "RESULTS_DIR", empty)
    monkeypatch.setattr(shared_llm_benchmark, "MODELS_DIR", empty)
    monkeypatch.setattr(multistep_benchmark, "RESULTS_DIR", empty)
    monkeypatch.setattr(multistep_benchmark, "MODELS_DIR", empty)

    section = whats_new._build_benchmarks_section()
    assert section["error"]
    for suite in section["suites"]:
        assert suite["top_models"] == []
        assert suite["error"]
        assert suite["error"].startswith("No complete ")
    general = next(s for s in section["suites"] if s["type"] == "general")
    assert general["error"] == "No complete general benchmark runs found."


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
        whats_new, "_build_benchmarks_section", lambda *args, **kwargs: {"generated_at": None, "suites": [], "error": None}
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
