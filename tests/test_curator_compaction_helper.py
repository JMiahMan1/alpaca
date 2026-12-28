"""Regression tests for _smaller_copy() compaction helper selection."""

from __future__ import annotations

import pytest

from curator.router import PlanEntry
from curator.scheduler import LeaseManager
from curator.store import Store, record_route_failure
from tests.curator_fakes import Clock, FakeHandle, FakeHarness, init_worktree, route_row, seed_route
from tests.test_curator_supervisor import create_job, make_supervisor, write_brief


class CompactingHarness(FakeHarness):
    def __init__(self, *, worktree: str, failing_models: set[str] | None = None) -> None:
        super().__init__(worktree=worktree)
        self.compaction_calls: list[str] = []
        self.failing_models = failing_models or set()

    def compacted_copy(self, session_id: str, model: str, *, cwd: str) -> str:
        self.compaction_calls.append(model)
        if model in self.failing_models:
            raise RuntimeError(f"{model} busy")
        return f"compact-{session_id}-{model}"


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "curator.db")
    yield s
    s.close()


def _plan_entry(store: Store, native_id: str, *, provider_id: str, group: str, context_tokens: int) -> PlanEntry:
    row = route_row(native_id, provider_id=provider_id, concurrency_group=group, context_tokens=context_tokens)
    seed_route(
        store,
        str(row["id"]),
        provider_id=str(row["provider_id"]),
        native_id=str(row["native_id"]),
        model_id=str(row["model_id"]),
    )
    return PlanEntry(route=row, provider=provider_id)


def test_smaller_copy_prefers_idle_group_over_full_group_and_skips_cooling(store, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    wt = init_worktree(tmp_path / "wt")
    clock = Clock()
    leases = LeaseManager(store)
    leases.set_capacity("account:opencode", 1)
    leases.set_capacity("account:nvidia", 2)
    leases.acquire("account:opencode", "other-job", now_epoch=clock())

    harness = CompactingHarness(worktree=wt)
    sup = make_supervisor(store, harness, lambda *a, **k: FakeHandle(exit_after=1), clock, leases=leases)
    job_id = create_job(sup, wt, write_brief(tmp_path))
    job = sup.job(job_id) or {}

    busy_helper = _plan_entry(store, "opencode/iceman-free", provider_id="opencode", group="account:opencode", context_tokens=200_000)
    cooling_helper = _plan_entry(store, "orcarouter/cool-200k", provider_id="orcarouter", group="account:orcarouter", context_tokens=200_000)
    idle_helper = _plan_entry(store, "nvidia/idle-200k", provider_id="nvidia", group="account:nvidia", context_tokens=200_000)
    target = _plan_entry(store, "nvidia/small-131k", provider_id="nvidia", group="account:nvidia", context_tokens=131_072)

    record_route_failure(
        store,
        cooling_helper.route_id,
        str(cooling_helper.route["model_id"]),
        "orcarouter",
        None,
        "rate_limited",
        clock(),
        detail="429",
    )
    sup._plans[job_id] = [busy_helper, cooling_helper, idle_helper, target]

    copy, err = sup._smaller_copy(job, target, "ses_big", 142_000)
    assert err == ""
    assert copy == "compact-ses_big-nvidia/idle-200k"
    assert harness.compaction_calls == ["nvidia/idle-200k"]


def test_smaller_copy_falls_back_to_busy_helper_when_no_idle_helper_succeeds(store, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    wt = init_worktree(tmp_path / "wt")
    clock = Clock()
    leases = LeaseManager(store)
    leases.set_capacity("account:opencode", 1)
    leases.acquire("account:opencode", "other-job", now_epoch=clock())

    harness = CompactingHarness(worktree=wt, failing_models={"nvidia/idle-200k"})
    sup = make_supervisor(store, harness, lambda *a, **k: FakeHandle(exit_after=1), clock, leases=leases)
    job_id = create_job(sup, wt, write_brief(tmp_path))
    job = sup.job(job_id) or {}

    busy_helper = _plan_entry(store, "opencode/iceman-free", provider_id="opencode", group="account:opencode", context_tokens=200_000)
    idle_helper = _plan_entry(store, "nvidia/idle-200k", provider_id="nvidia", group="account:nvidia", context_tokens=200_000)
    target = _plan_entry(store, "nvidia/small-131k", provider_id="nvidia", group="account:nvidia", context_tokens=131_072)
    sup._plans[job_id] = [busy_helper, idle_helper, target]

    copy, err = sup._smaller_copy(job, target, "ses_big", 142_000)
    assert err == ""
    assert copy == "compact-ses_big-opencode/iceman-free"
    assert harness.compaction_calls == ["nvidia/idle-200k", "opencode/iceman-free"]
