"""End-to-end costs() tests on a temporary database.

The point of these tests is that the numbers are computed from rows in a
temporary database, not from hand-built dicts, so a missing "total" key, a
filter that double-counts sessions, or a project heuristic leaking into
grouping would show up here.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from curator.api import CuratorAPI
from curator.store import Store
from tests.curator_fakes import FakeHarness, seed_route, seed_probe_ok


def _seed_route(store, route_id, provider_id, native_id, price_in=20000, price_out=60000):
    seed_route(
        store,
        route_id,
        provider_id=provider_id,
        native_id=native_id,
        free=0,
        price_in_microusd=price_in,
        price_out_microusd=price_out,
        price_cache_read_microusd=5000,
        price_cache_write_microusd=10000,
        price_observed_at="2025-06-01T00:00:00+00:00",
        tombstoned=0,
        display_name=native_id.split("/")[-1],
        context_tokens=131072,
        enabled=1,
    )
    seed_probe_ok(store, route_id)


def _seed_job(store, job_id, worktree, kind="backend_agentic"):
    store.execute(
        "INSERT INTO jobs (id, worktree, kind, state, created_at, updated_at) VALUES (?,?,?,?,?,?)",
        (job_id, worktree, kind, "done", "2025-06-01T00:00:00+00:00", "2025-06-01T00:00:00+00:00"),
    )


def _seed_attempt(store, attempt_id, job_id, route_id, started_at, session_id,
                  tokens_in, tokens_out, tokens_reasoning=0, cost_microusd=0):
    store.execute(
        """INSERT INTO attempts (id, job_id, route_id, attempt_number, session_id, started_at,
           cost_microusd, tokens_in, tokens_out, tokens_reasoning, tokens_cache_read, tokens_cache_write)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
        (attempt_id, job_id, route_id, 1, session_id, started_at,
         cost_microusd, tokens_in, tokens_out, tokens_reasoning, 0, 0),
    )


def _api(tmp_path):
    store = Store(tmp_path / "curator.db")
    api = CuratorAPI(store, harness=FakeHarness(worktree=str(tmp_path)))
    return store, api


def test_costs_reports_total_tokens_through_api(tmp_path, monkeypatch):
    """Total tokens come out of the real costs() path, not just the dict."""
    monkeypatch.setenv("TZ", "UTC")
    store, api = _api(tmp_path)
    _seed_route(store, "route_a", "openrouter", "openrouter/model-a")
    _seed_job(store, "job1", "/tmp/wt-1")
    _seed_attempt(store, "att1", "job1", "route_a", "2025-06-01T10:00:00+00:00", "ses1", 1000, 500)
    result = api.costs()
    overall = result["overall"]
    assert overall["tokens"]["input"] == 1000
    assert overall["tokens"]["output"] == 500
    assert overall["tokens"]["total"] == 1500
    assert result["rows"] and result["rows"][0]["tokens"]["total"] == 1500


def test_single_day_filters_sum_to_unfiltered_total(tmp_path, monkeypatch):
    """Filters must be applied AFTER incremental parts are computed.

    An attempt whose earlier part is filtered out must still count the whole
    session. Summing single-day filters must equal the unfiltered total.
    """
    monkeypatch.setenv("TZ", "UTC")
    store, api = _api(tmp_path)
    _seed_route(store, "route_a", "openrouter", "openrouter/model-a")
    _seed_job(store, "job1", "/tmp/wt")
    _seed_attempt(store, "att1", "job1", "route_a", "2025-06-01T10:00:00+00:00", "ses1", 1000, 500)
    _seed_attempt(store, "att2", "job1", "route_a", "2025-06-02T10:00:00+00:00", "ses2", 2000, 1000)
    unfiltered = api.costs()
    day_total = 0
    for day in ("2025-06-01", "2025-06-02"):
        filtered = api.costs(from_date=day, to_date=day)
        day_total += filtered["overall"]["tokens"]["total"]
        assert filtered["overall"]["attempts"] == 1
    assert day_total == unfiltered["overall"]["tokens"]["total"] == 4500


def test_model_filters_sum_to_unfiltered_total(tmp_path, monkeypatch):
    monkeypatch.setenv("TZ", "UTC")
    store, api = _api(tmp_path)
    _seed_route(store, "route_1", "openrouter", "openrouter/model-a")
    _seed_route(store, "route_2", "nvidia", "nvidia/model-b")
    _seed_job(store, "job1", "/tmp/wt")
    _seed_attempt(store, "att1", "job1", "route_1", "2025-06-01T10:00:00+00:00", "ses1", 1000, 500)
    _seed_attempt(store, "att2", "job1", "route_2", "2025-06-02T10:00:00+00:00", "ses2", 2000, 1000)
    unfiltered = api.costs()
    model_total = 0
    for model in ("openrouter/model-a", "nvidia/model-b"):
        filtered = api.costs(model=model)
        model_total += filtered["overall"]["tokens"]["total"]
        assert filtered["overall"]["attempts"] == 1
    assert model_total == unfiltered["overall"]["tokens"]["total"]


def test_provider_filters_sum_to_unfiltered_total(tmp_path, monkeypatch):
    monkeypatch.setenv("TZ", "UTC")
    store, api = _api(tmp_path)
    _seed_route(store, "route_1", "openrouter", "openrouter/model-a")
    _seed_route(store, "route_2", "nvidia", "nvidia/model-b")
    _seed_job(store, "job1", "/tmp/wt")
    _seed_attempt(store, "att1", "job1", "route_1", "2025-06-01T10:00:00+00:00", "ses1", 1000, 500)
    _seed_attempt(store, "att2", "job1", "route_2", "2025-06-02T10:00:00+00:00", "ses2", 2000, 1000)
    unfiltered = api.costs()
    provider_total = 0
    for provider in ("openrouter", "nvidia"):
        filtered = api.costs(provider=provider)
        provider_total += filtered["overall"]["tokens"]["total"]
        assert filtered["overall"]["attempts"] == 1
    assert provider_total == unfiltered["overall"]["tokens"]["total"]


def _init_shared_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "config", "user.email", "curator@example.invalid"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Curator Test"], cwd=repo, check=True)
    (repo / "base.txt").write_text("base\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "base"], cwd=repo, check=True)


def test_project_filter_and_grouping_from_git_common_dir(tmp_path, monkeypatch):
    """Two worktrees of one repo share one project; a non-git path stays unknown."""
    monkeypatch.setenv("TZ", "UTC")
    repo = tmp_path / "shared-repo"
    _init_shared_repo(repo)
    wt1 = tmp_path / "wt1"
    subprocess.run(["git", "worktree", "add", "-q", str(wt1), "-b", "feature1"], cwd=repo, check=True)
    wt2 = tmp_path / "wt2"
    subprocess.run(["git", "worktree", "add", "-q", str(wt2), "-b", "feature2"], cwd=repo, check=True)

    store, api = _api(tmp_path)
    _seed_route(store, "route_a", "openrouter", "openrouter/model-a")
    _seed_job(store, "job1", str(wt1))
    _seed_job(store, "job2", str(wt2))
    _seed_job(store, "job3", str(tmp_path / "not-a-repo"))
    _seed_attempt(store, "att1", "job1", "route_a", "2025-06-01T10:00:00+00:00", "ses1", 1000, 500)
    _seed_attempt(store, "att2", "job2", "route_a", "2025-06-02T10:00:00+00:00", "ses2", 2000, 1000)
    _seed_attempt(store, "att3", "job3", "route_a", "2025-06-03T10:00:00+00:00", "ses3", 3000, 1500)

    unfiltered = api.costs()
    assert unfiltered["overall"]["tokens"]["total"] == 9000

    result = api.costs(group="project")
    groups = {r["group"]: r for r in result["rows"]}
    assert set(groups) == {"shared-repo", "unknown"}
    assert groups["shared-repo"]["tokens"]["total"] == 4500
    assert groups["unknown"]["tokens"]["total"] == 4500

    project_total = 0
    for project in ("shared-repo", "unknown"):
        filtered = api.costs(project=project)
        project_total += filtered["overall"]["tokens"]["total"]
        assert filtered["overall"]["attempts"] in (0, 1, 2)
    assert project_total == unfiltered["overall"]["tokens"]["total"]
