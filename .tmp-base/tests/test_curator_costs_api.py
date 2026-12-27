"""End-to-end costs() tests on a temporary database.

The point of these tests is that the numbers are computed from rows in a
temporary database, not from hand-built dicts, so a missing "total" key, a
filter that double-counts sessions, or a project heuristic leaking into
grouping would show up here.
"""

from __future__ import annotations

import subprocess
from datetime import UTC, datetime
from pathlib import Path

from curator.api import CuratorAPI
from curator.store import Store
from tests.curator_fakes import FakeHarness, seed_probe_ok, seed_route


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


def test_a_cleaned_up_folder_keeps_its_project(tmp_path, monkeypatch):
    """Merged work loses its folder; its cost still belongs to the project."""
    monkeypatch.setenv("TZ", "UTC")
    repo = tmp_path / "shared-repo"
    _init_shared_repo(repo)
    (tmp_path / "shared-repo-notes").mkdir()
    store, api = _api(tmp_path)
    _seed_route(store, "route_a", "openrouter", "openrouter/model-a")
    folders = {"job1": repo, "job2": tmp_path / "shared-repo-gone", "job3": tmp_path / "other-gone", "job4": tmp_path / "shared-repo-notes"}
    for n, (job, folder) in enumerate(folders.items()):
        _seed_job(store, job, str(folder))
        _seed_attempt(store, f"att{n}", job, "route_a", f"2025-06-0{n + 1}T10:00:00+00:00", f"ses{n}", 1000, 0)

    groups = {r["group"]: r["attempts"] for r in api.costs(group="project")["rows"]}

    assert groups == {"shared-repo": 2, "unknown": 2}  # a folder that is still there is never guessed


def test_today_and_this_week_compare_the_same_span_whatever_dates_are_chosen(tmp_path, monkeypatch):
    monkeypatch.setenv("TZ", "UTC")
    now = datetime(2025, 6, 4, 10, 0, tzinfo=UTC)  # a Wednesday morning

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now.astimezone(tz)

    monkeypatch.setattr("curator.api.datetime", Clock)
    store, api = _api(tmp_path)
    _seed_route(store, "route_a", "openrouter", "openrouter/model-a")
    _seed_job(store, "job1", str(tmp_path))
    for n, started in enumerate((
        "2025-05-27T09:00:00+00:00",  # last week's Tuesday
        "2025-05-30T09:00:00+00:00",  # last week, but later than Wednesday 10:00
        "2025-06-03T09:00:00+00:00",  # yesterday morning
        "2025-06-03T20:00:00+00:00",  # yesterday evening: not yet comparable
        "2025-06-04T09:00:00+00:00",  # today
    )):
        _seed_attempt(store, f"att{n}", "job1", "route_a", started, f"ses{n}", 1000, 0)

    whole = api.costs(group="model")
    one_day = api.costs(group="model", from_date="2025-05-27", to_date="2025-05-27")

    assert whole["overall"]["today"]["would_change_pct"] == 0.0
    assert whole["overall"]["week"]["would_change_pct"] == 200.0
    assert one_day["overall"]["attempts"] == 1
    assert one_day["overall"]["today"] == whole["overall"]["today"]
    assert one_day["overall"]["week"] == whole["overall"]["week"]
    assert [day["date"] for day in one_day["series"]] == ["2025-05-27"]
    assert one_day["coverage"]["attempts_without_price"] == 0


def test_a_count_the_harness_finished_later_is_made_good(tmp_path, monkeypatch):
    """What a session used after its run was closed, or a count that failed, is not lost."""
    monkeypatch.setenv("TZ", "UTC")
    store, api = _api(tmp_path)
    _seed_route(store, "route_a", "openrouter", "openrouter/model-a", price_in=1_000_000, price_out=0)
    _seed_job(store, "job1", "/tmp/wt-1")
    _seed_attempt(store, "first", "job1", "route_a", "2025-06-01T10:00:00+00:00", "ses1", 1_000_000, 0)
    _seed_attempt(store, "last", "job1", "route_a", "2025-06-01T11:00:00+00:00", "ses1", None, None)
    store.execute("UPDATE attempts SET ended_at=started_at, tokens_reasoning=NULL, tokens_cache_read=NULL,"
                  " tokens_cache_write=NULL WHERE id='last'")
    store.execute("UPDATE attempts SET ended_at=started_at WHERE id='first'")
    asked = []

    def session_detail(session_id, *, cwd):
        asked.append(session_id)
        return {"tokens": {"input": 3_000_000, "output": 0, "reasoning": 0, "cache": {"read": 0, "write": 0}}}

    monkeypatch.setattr(api.harness, "session_detail", session_detail)
    monkeypatch.setattr(api, "harness_for", lambda name: api.harness)
    assert api.costs()["overall"]["would_have_cost_usd"] == 1.0
    assert api.backfill_attempt_tokens() == {"scanned": 1, "updated": 1}
    assert api.costs()["overall"]["would_have_cost_usd"] == 3.0
    api.backfill_attempt_tokens()
    assert asked == ["ses1"], "an old run is asked once, or the older ones never get their turn"


def test_only_runs_that_used_tokens_count_as_without_a_price(tmp_path, monkeypatch):
    monkeypatch.setenv("TZ", "UTC")
    store, api = _api(tmp_path)
    seed_route(store, "route_free", provider_id="opencode", native_id="opencode/nobody-sells-this-free", free=1)
    _seed_job(store, "job1", "/tmp/wt-1")
    _seed_attempt(store, "used", "job1", "route_free", "2025-06-01T10:00:00+00:00", "ses1", 900, 100)
    _seed_attempt(store, "idle", "job1", "route_free", "2025-06-01T11:00:00+00:00", "ses2", 0, 0)
    result = api.costs(group="model")
    assert result["coverage"]["attempts_without_price"] == 1
    assert result["coverage"]["tokens_without_price"] == 1000
    assert result["rows"][0]["attempts_without_price"] == 1
