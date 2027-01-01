"""Jobs recover instead of ending early or being parked (Dec 2026)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from curator.catalog import DiscoveredRoute, concurrency_group, quota_group
from curator.harness import opencode_message_id
from curator.probes import classify_output
from curator.provider_status import parse_reset
from curator.reviewer import parse_review_verdict
from curator.router import MAX_COOLDOWN_S, PlanEntry, Router, cooldown_seconds, rotate_after_throttle
from curator.scheduler import LeaseManager
from curator.store import Store, epoch_to_iso, iso_to_epoch, utc_now_iso
from curator.supervisor import Supervisor, SupervisorConfig
from curator.task_files import register_task_file, set_task_file_item, tick_task_file
from tests.curator_fakes import Clock, FakeHandle, FakeHarness, init_worktree, scripted_launcher

CAP = "Error: Per-user daily cap of $5.00 reached; resets at UTC midnight"


@pytest.fixture
def store(tmp_path):
    store = Store(tmp_path / "curator.db")
    yield store
    store.close()


def route(native: str, group: str) -> dict:
    return {
        "id": f"route_{native}", "native_id": native, "provider_id": group, "provider": group,
        "quota_group": f"quota:{group}", "concurrency_group": f"account:{group}", "free": 1,
        "privacy_class": "hosted",
    }


def selection(*routes: dict) -> SimpleNamespace:
    return SimpleNamespace(ranked=[SimpleNamespace(route=item) for item in routes])


def make_supervisor(store, tmp_path, leases):
    worktree = init_worktree(tmp_path / "wt")
    clock = Clock()
    launcher = scripted_launcher([FakeHandle(exit_after=1, exit_code=1) for _ in range(20)])
    supervisor = Supervisor(
        store, FakeHarness(worktree=worktree), launcher,
        router=Router(sleep=lambda _s: None, leases=leases), leases=leases, clock=clock,
        sleep=lambda seconds: clock.advance(seconds), config=SupervisorConfig(poll_s=60),
    )
    brief = tmp_path / "brief.md"
    brief.write_text("fix it\n", encoding="utf-8")
    job_id = supervisor.create_job(worktree=worktree, brief_path=str(brief), kind="backend_agentic")
    return supervisor, job_id, launcher


# ---------------------------------------------------------------- requeue
def test_a_failed_route_beside_busy_ones_requeues_the_job(store, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    leases = LeaseManager(store)
    leases.set_capacity("account:busy", 1)
    assert leases.acquire("account:busy", "other_job") is not None
    supervisor, job_id, launcher = make_supervisor(store, tmp_path, leases)

    result = supervisor.run(job_id, selection(route("m1", "open"), route("m2", "busy")))

    assert launcher.calls, "the open route was tried"
    assert result["status"] == "requeued"
    assert result["retry_after_s"] > 0
    assert supervisor.job(job_id)["state"] == "queued"
    assert "FAILED" not in [event["type"] for event in store.events(job_id)]
    again = supervisor.run(job_id, selection(route("m2", "busy"), route("m1", "open")))
    assert again["retry_after_s"] == 2 * result["retry_after_s"], "the wait backs off"


def test_a_job_still_fails_when_every_route_really_failed(store, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    supervisor, job_id, _ = make_supervisor(store, tmp_path, LeaseManager(store))
    result = supervisor.run(job_id, selection(route("m1", "a"), route("m2", "b")))
    assert result["status"] == "failed"


# --------------------------------------------------------------- cooldowns
def test_daily_cap_is_a_spent_quota_and_still_asked_again_soon():
    outcome = classify_output(CAP, 1)
    assert outcome.state == "quota_exhausted"
    now = 1_800_000_000.0
    reset = parse_reset(CAP, now)
    assert reset is not None and reset % 86400 == 0 and 0 < reset - now <= 86400
    assert cooldown_seconds("quota_exhausted", CAP, now) == MAX_COOLDOWN_S == 15 * 60


def test_cooldown_lengths_follow_the_failure():
    assert cooldown_seconds("caller_error") == 0
    no_access = "Error: This API key does not have access to model a/b."
    assert cooldown_seconds("unavailable", no_access) == cooldown_seconds("credit_error") == MAX_COOLDOWN_S
    assert cooldown_seconds("rate_limited") < cooldown_seconds("quota_exhausted") <= MAX_COOLDOWN_S
    assert cooldown_seconds("rate_limited", "retry in 5m", 1000.0) == 300
    assert cooldown_seconds("quota_exhausted", "retry in 900h", 1000.0) == MAX_COOLDOWN_S


def test_a_rejected_key_behind_opencode_does_not_rule_out_the_other_accounts():
    def entry(native: str, account: str) -> PlanEntry:
        return PlanEntry(route={**route(native, account), "provider": "opencode"}, provider="opencode")

    spent, sibling, other = entry("a/1", "a"), entry("a/2", "a"), entry("b/1", "b")
    remaining, skipped = rotate_after_throttle([sibling, other], spent, "auth_error")
    assert remaining == [other] and skipped == [sibling]


def test_ollama_cloud_has_its_own_account_group():
    def discovered(native: str) -> SimpleNamespace:
        return SimpleNamespace(is_local=False, provider="opencode", native_id=native, free=True)

    assert DiscoveredRoute is not None
    assert concurrency_group(discovered("ollama-cloud/x")) != concurrency_group(discovered("opencode/x"))
    assert quota_group(discovered("ollama-cloud/x")) != quota_group(discovered("opencode/x"))


# ---------------------------------------------------------------- watchdog
def test_time_in_the_queue_is_not_runtime(store, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    supervisor, job_id, _ = make_supervisor(store, tmp_path, LeaseManager(store))
    cfg = {"max_runtime_s": 3600, "no_progress_s": 10**12, "max_fallthroughs": 20, "max_attempts": 30,
           "max_requeue_loops": 10, "stuck_queued_s": 1800}
    store.append_event(job_id, "JOB_STARTED", {})
    started = store.fetchone("SELECT created_at FROM job_events WHERE job_id=? AND type='JOB_STARTED'", (job_id,))
    start = iso_to_epoch(started["created_at"])
    store.execute("UPDATE jobs SET state='running', created_at=? WHERE id=?", (epoch_to_iso(start - 7200), job_id))
    job = store.fetchone("SELECT * FROM jobs WHERE id=?", (job_id,))
    assert supervisor._watchdog_check_job(job, start + 1, cfg) is None
    stopped = supervisor._watchdog_check_job(job, start + 3700, cfg)
    assert stopped is not None and "without a commit" in stopped["reason"]


# ------------------------------------------------------- reviewer, delivery
def test_verdict_is_found_among_other_braces():
    raw = 'I read {"a": 1} and fn() { return } first.\n```json\n{"verdict": "approved", "summary": "ok", "issues": []}\n```\nDone {x}'
    assert parse_review_verdict(raw)["verdict"] == "approved"
    assert parse_review_verdict("looks fine to me {}")["verdict"] == "unparseable"


def test_message_ids_are_accepted_by_opencode_and_stable():
    first = opencode_message_id("rem_9:123")
    assert first.startswith("msg_") and first[4:].isalnum()
    assert first == opencode_message_id("rem_9:123") != opencode_message_id("rem_9:124")
    assert opencode_message_id("msg_abc123") == "msg_abc123"


# -------------------------------------------------------------- task files
class Feed:
    def __init__(self, store: Store, root: Path, tasks: int = 1) -> None:
        self.store, self.root, self.payloads = store, root, []
        md = root / "TASKS.md"
        md.write_text("### Queue\n" + "".join(f"- [ ] Task number {i} here\n" for i in range(tasks)), encoding="utf-8")
        self.id = register_task_file(store, path=str(md), repo_root=str(root), max_concurrent=1)["id"]

    def submit(self, payload: dict) -> dict:
        self.payloads.append(payload)
        job_id = f"job_{len(self.payloads)}"
        self.store.execute(
            "INSERT INTO jobs (id, created_at, updated_at, requested_by, worktree, brief_path, kind, lane, priority,"
            " privacy, state) VALUES (?, 'x', 'x', 't', ?, 'b', 'backend_agentic', 3, 3, 'dev', 'running')",
            (job_id, payload["worktree"]),
        )
        return {"job_id": job_id}

    def tick(self, **kwargs) -> dict:
        return tick_task_file(self.store, self.id, self.submit, **{"create_worktree": False, **kwargs})

    def end(self, state: str, reason: str = "") -> None:
        job_id = f"job_{len(self.payloads)}"
        self.store.execute("UPDATE jobs SET state=? WHERE id=?", (state, job_id))
        if reason:
            self.store.append_event(job_id, "JOB_NEEDS_HUMAN", {"reason": reason})

    def item(self) -> dict:
        return dict(self.store.fetchone("SELECT * FROM task_file_items ORDER BY created_at, rowid"))


@pytest.mark.parametrize("state", ["needs_human", "failed"])
def test_a_stopped_item_keeps_retrying_with_a_cooldown(store, tmp_path, state):
    """A retryable stop never ends the item: it goes back to pending, waits out a cooldown, runs again."""
    feed = Feed(store, tmp_path)
    feed.tick()
    feed.end(state, "ran an hour without a commit")
    feed.tick()
    # Back to pending with retry guidance, but the cooldown holds the dispatch.
    assert len(feed.payloads) == 1
    item = feed.item()
    assert (item["status"], item["retries"], item["last_reason"]) == ("pending", 1, "ran an hour without a commit")
    assert item["next_retry_at"] is not None
    cooldown_s = iso_to_epoch(item["next_retry_at"]) - iso_to_epoch(utc_now_iso())
    assert 20 < cooldown_s <= 60, "first retry waits about half a minute"
    feed.tick()  # still cooling down
    assert len(feed.payloads) == 1
    # Once the cooldown passes, the retry goes out carrying the reason.
    store.execute("UPDATE task_file_items SET next_retry_at=NULL")
    feed.tick()
    assert len(feed.payloads) == 2
    assert "This is retry 1" in feed.payloads[1]["brief"]
    assert "ran an hour without a commit" in feed.payloads[1]["brief"]
    # And it keeps going: another stop retries again, never terminally failed.
    feed.end(state, "again")
    feed.tick()
    assert feed.item()["status"] == "pending" and feed.item()["retries"] == 2
    store.execute("UPDATE task_file_items SET next_retry_at=NULL")
    feed.tick()
    assert len(feed.payloads) == 3
    assert (feed.item()["status"], feed.item()["last_reason"]) == ("dispatched", "again")


def test_a_genuine_question_is_surfaced_and_not_replaced(store, tmp_path):
    """needs_human with a concrete question (self-recovery exhausted) stays for a person."""
    feed = Feed(store, tmp_path)
    feed.tick()
    feed.end("needs_human", "which storage backend should the cache use?")
    store.append_event("job_1", "RECOVERY_EXHAUSTED", {"job_id": "job_1", "question": "which storage backend?"})
    feed.tick()
    for _ in range(3):
        feed.tick()
    assert len(feed.payloads) == 1, "no replacement run races the question"
    assert feed.item()["status"] == "dispatched", "the item stays linked to the job asking"


def test_retry_backoff_grows_and_caps(store, tmp_path):
    feed = Feed(store, tmp_path)
    feed.tick()
    for expected in (1, 2, 3, 4, 5):
        feed.end("failed", "boom")
        feed.tick()
        item = feed.item()
        assert item["status"] == "pending" and item["retries"] == expected
        cooldown_s = iso_to_epoch(item["next_retry_at"]) - iso_to_epoch(utc_now_iso())
        assert cooldown_s <= 30 * (expected + 1) + 5
        assert cooldown_s <= 305
        store.execute("UPDATE task_file_items SET next_retry_at=NULL")
        feed.tick()


def test_a_cancelled_item_is_not_retried(store, tmp_path):
    feed = Feed(store, tmp_path)
    feed.tick()
    feed.end("cancelled")
    feed.tick()
    assert len(feed.payloads) == 1 and feed.item()["status"] == "failed"


def test_status_follows_the_job_after_review(store, tmp_path):
    feed = Feed(store, tmp_path)
    feed.tick()
    seen = []
    for state in ("awaiting_review", "queued", "done", "queued", "done"):
        feed.end(state)
        feed.tick()
        seen.append(feed.item()["status"])
    assert seen == ["in_review", "dispatched", "completed", "dispatched", "completed"]
    assert len(feed.payloads) == 1


def test_historical_and_operator_completions_stay(store, tmp_path):
    feed = Feed(store, tmp_path)
    feed.tick()
    feed.end("failed")
    assert set_task_file_item(store, feed.id, feed.item()["id"], status="completed")["status"] == "completed"
    feed.tick()
    assert feed.item()["status"] == "completed" and len(feed.payloads) == 1


def test_an_item_waits_for_a_busy_worktree_and_others_go_ahead(store, tmp_path):
    repo = Path(init_worktree(tmp_path / "repo"))
    feed = Feed(store, repo, tasks=2)
    first = store.fetchone("SELECT 1 FROM task_file_items")
    assert first is None
    from curator.task_files import parse_markdown_tasks

    keys = [task["task_key"][:8] for task in parse_markdown_tasks((repo / "TASKS.md").read_text())]
    busy = f"{repo.resolve()}-tf-{keys[0]}"
    store.execute(
        "INSERT INTO jobs (id, created_at, updated_at, requested_by, worktree, brief_path, kind, lane, priority,"
        " privacy, state) VALUES ('manual', 'x', 'x', 't', ?, 'b', 'backend_agentic', 3, 3, 'dev', 'queued')",
        (busy,),
    )
    result = feed.tick(create_worktree=True)
    assert [item["title"] for item in result["dispatched"]] == ["Task number 1 here"]
    subprocess.run(["git", "-C", str(repo), "worktree", "prune"], check=True)
    assert json.dumps(feed.payloads[0]["worktree"]) != json.dumps(busy)


def test_rejected_work_is_never_done_and_its_note_reaches_the_retry(store, tmp_path):
    from curator.api import CuratorAPI

    api = CuratorAPI(store, harness=FakeHarness(worktree=str(tmp_path)))
    feed = Feed(store, tmp_path)
    feed.tick()
    feed.end("awaiting_review")
    feed.tick()
    api.record_review("job_1", "rejected", "the value is never used")
    assert api.job("job_1")["state"] == "rejected"
    # A job refused before that was settled at once is still cleared up later.
    store.execute("UPDATE jobs SET state='awaiting_review' WHERE id='job_1'")
    result = api.reconcile_pushed_jobs(fetch=False, search_roots=[])
    assert result["jobs"] == [{"job_id": "job_1", "decision": "rejected"}]
    assert api.job("job_1")["state"] == "rejected"
    feed.tick()
    assert feed.item()["status"] == "pending", "the rejected item is queued for a retry"
    store.execute("UPDATE task_file_items SET next_retry_at=NULL")
    feed.tick()
    assert len(feed.payloads) == 2 and "the value is never used" in feed.payloads[1]["brief"]


def test_waiting_for_a_free_provider_is_short_and_never_a_loop(store, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    supervisor, job_id, launcher = make_supervisor(store, tmp_path, LeaseManager(store))
    leases = supervisor.leases
    leases.set_capacity("account:busy", 1)
    assert leases.acquire("account:busy", "other_job") is not None
    cooling = route("m1", "cooling")
    monkeypatch.setattr("curator.supervisor.is_route_cooling", lambda _s, route_id, *_a: route_id == cooling["id"])
    for _ in range(12):
        result = supervisor.run(job_id, selection(cooling, route("m2", "busy")))
        assert result["status"] == "requeued" and 0 < result["retry_after_s"] <= 120
    assert not launcher.calls
    assert supervisor._requeues_after_attempts(job_id) == 0


@pytest.mark.parametrize("fresh_start", ["REVIEW_VERDICT", "AI_FIXUP_QUEUED", "JOB_RECOVERED"])
def test_work_that_was_sent_back_starts_its_count_again(store, tmp_path, monkeypatch, fresh_start):
    """A job sent back by a person was stopped 25 seconds later for the 30 tries before it."""
    monkeypatch.chdir(tmp_path)
    supervisor, job_id, _ = make_supervisor(store, tmp_path, LeaseManager(store))
    cfg = {"max_runtime_s": 10**12, "no_progress_s": 10**12, "max_fallthroughs": 20, "max_attempts": 30,
           "max_requeue_loops": 10, "stuck_queued_s": 1800}
    store.execute("UPDATE jobs SET state='running' WHERE id=?", (job_id,))
    for index in range(30):
        store.append_event(job_id, "ATTEMPT_STARTED", {"native_id": "m", "attempt_id": str(index)})
        store.append_event(job_id, "ROUTE_FALLTHROUGH", {"native_id": "m"})
    store.append_event(job_id, fresh_start, {"verdict": "send_back"})
    store.append_event(job_id, "ATTEMPT_STARTED", {"native_id": "m", "attempt_id": "new"})
    job = store.fetchone("SELECT * FROM jobs WHERE id=?", (job_id,))
    now = iso_to_epoch(job["updated_at"])
    assert supervisor._watchdog_check_job(job, now, cfg) is None


@pytest.mark.parametrize(("not_its_fault", "stopped"), [(12, False), (0, True)])
def test_full_providers_and_restarts_are_no_tries_of_the_job(store, tmp_path, monkeypatch, not_its_fault, stopped):
    monkeypatch.chdir(tmp_path)
    supervisor, job_id, _ = make_supervisor(store, tmp_path, LeaseManager(store))
    cfg = {"max_runtime_s": 10**12, "no_progress_s": 10**12, "max_fallthroughs": 20, "max_attempts": 30,
           "max_requeue_loops": 10, "stuck_queued_s": 1800}
    store.execute("UPDATE jobs SET state='running' WHERE id=?", (job_id,))
    store.append_event(job_id, "JOB_RECOVERED", {})
    for index in range(30):
        store.append_event(job_id, "ATTEMPT_STARTED", {"native_id": "m", "attempt_id": str(index)})
    for _ in range(not_its_fault // 3):
        store.append_event(job_id, "ROUTE_FALLTHROUGH", {"native_id": "m"})
        store.append_event(job_id, "MAINTENANCE_INTERRUPTED", {})
        store.append_event(job_id, "RESUMED", {"reason": "curator restarted"})
    job = store.fetchone("SELECT * FROM jobs WHERE id=?", (job_id,))
    assert (supervisor._watchdog_check_job(job, iso_to_epoch(job["updated_at"]), cfg) is not None) == stopped


@pytest.mark.parametrize(("why", "stopped"), [("quota_exhausted", False), ("paid_only", False), ("verification_failed", True)])
def test_models_that_refuse_never_stop_a_job(store, tmp_path, monkeypatch, why, stopped):
    """Twenty full models are a reason to ask the next one. Eight jobs went to a person for it."""
    monkeypatch.chdir(tmp_path)
    supervisor, job_id, _ = make_supervisor(store, tmp_path, LeaseManager(store))
    cfg = {"max_runtime_s": 10**12, "no_progress_s": 10**12, "max_fallthroughs": 20, "max_attempts": 30,
           "max_requeue_loops": 10, "stuck_queued_s": 10**12}
    for index in range(40):
        store.append_event(job_id, "ATTEMPT_STARTED", {"native_id": f"m{index}", "attempt_id": str(index)})
        store.append_event(job_id, "ROUTE_FALLTHROUGH", {"native_id": f"m{index}", "classification": why})
    for _ in range(12):
        store.append_event(job_id, "CAPACITY_REQUEUE", {"attempts": 5, "worked": 5 if stopped else 0})
    for state in ("running", "queued"):
        store.execute("UPDATE jobs SET state=? WHERE id=?", (state, job_id))
        job = store.fetchone("SELECT * FROM jobs WHERE id=?", (job_id,))
        assert (supervisor._watchdog_check_job(job, iso_to_epoch(job["updated_at"]), cfg) is not None) == stopped




# --------------------------------------------------- task file migration tests (point 4)
def test_migrate_retry_exhausted_items_converts_failed_to_pending(store, tmp_path):
    """migrate_retry_exhausted_items converts retry-exhausted failed items to pending."""
    from curator.task_files import migrate_retry_exhausted_items

    feed = Feed(store, tmp_path)
    feed.tick()
    # Simulate retry exhaustion - keep failing
    for _i in range(3):
        feed.end("failed", "all retries exhausted")
        store.execute("UPDATE task_file_items SET next_retry_at=NULL")
        feed.tick()
    # Now manually set job to failed to simulate old behavior (retry exhaustion)
    store.execute("UPDATE task_file_items SET status='failed', job_id=NULL, retries=10, last_reason='all retries exhausted'")
    item = feed.item()
    assert item["status"] == "failed"

    # Run migration
    results = migrate_retry_exhausted_items(store)
    assert results["converted"] == 1
    assert results["skipped_cancelled"] == 0

    # Item should now be pending
    item = feed.item()
    assert item["status"] == "pending"
    assert item["retries"] == 1
    assert item["next_retry_at"] is not None


def test_migrate_skips_cancelled_items(store, tmp_path):
    """Items explicitly cancelled stay failed after migration."""
    from curator.task_files import migrate_retry_exhausted_items

    feed = Feed(store, tmp_path)
    feed.tick()
    # Manually set to cancelled
    store.execute("UPDATE task_file_items SET status='failed', job_id=NULL, retries=10, last_reason='cancelled by operator'")
    item = feed.item()
    assert item["status"] == "failed"

    # Run migration
    results = migrate_retry_exhausted_items(store)
    assert results["converted"] == 0
    assert results["skipped_cancelled"] == 1

    # Item should still be failed
    item = feed.item()
    assert item["status"] == "failed"
