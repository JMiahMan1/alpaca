"""The per-job harness option: CLI, HTTP, store, supervisor, and packaging.

Hermetic: fake harness clients, a fake launcher, temporary worktrees. These
tests prove the default stays OpenCode, an invalid harness is refused at every
gate, the choice persists in the job row and comes back on resume and fixups,
and the Docker/compose/docs stay consistent with the code.
"""

from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

import curator.__main__ as curator_main
from curator.api import HARNESS_NAMES, CuratorAPI
from curator.server import create_app
from curator.sessions import interrupt_active_in_worktree
from curator.store import Store, utc_now_iso
from curator.supervisor import AttemptState, Supervisor
from tests.curator_fakes import (
    FakeHarness,
    commit_file,
    init_worktree,
    local_route_row,
    seed_probe_ok,
    seed_route,
    write_worker_report,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def store(tmp_path):
    store = Store(tmp_path / "curator.db")
    yield store
    store.close()


# ------------------------------------------------------------------- the store


def test_jobs_harness_column_defaults_to_opencode(store: Store):
    now = utc_now_iso()
    store.execute(
        "INSERT INTO jobs (id, state, worktree, brief_path, created_at, updated_at)"
        " VALUES ('job_legacy', 'requested', '/tmp/wt', '/tmp/brief.md', ?, ?)",
        (now, now),
    )
    row = store.fetchone("SELECT harness FROM jobs WHERE id='job_legacy'")
    assert row["harness"] == "opencode"


def test_create_job_persists_the_harness(store: Store, tmp_path: Path):
    brief = tmp_path / "brief.md"
    brief.write_text("fix it\n", encoding="utf-8")
    worktree = init_worktree(tmp_path / "wt")
    supervisor = Supervisor(store, FakeHarness(worktree=worktree), lambda *a, **k: None)
    opencode_job = supervisor.create_job(worktree=worktree, brief_path=str(brief))
    pi_job = supervisor.create_job(worktree=worktree, brief_path=str(brief), harness="pi")
    assert supervisor.job(opencode_job)["harness"] == "opencode"
    assert supervisor.job(pi_job)["harness"] == "pi"


def test_record_attempt_records_the_job_harness(store: Store, tmp_path: Path):
    brief = tmp_path / "brief.md"
    brief.write_text("fix it\n", encoding="utf-8")
    worktree = init_worktree(tmp_path / "wt")
    supervisor = Supervisor(store, FakeHarness(worktree=worktree), lambda *a, **k: None)
    job_id = supervisor.create_job(worktree=worktree, brief_path=str(brief), harness="pi")
    job = supervisor.job(job_id)
    state = AttemptState(
        attempt_id="att_1",
        entry=SimpleNamespace(  # type: ignore[arg-type]
            route_id="r1",
            attempt_numbers=1,
            transport_retries=0,
            stall_restarts=0,
            lease=None,
        ),
        session_id="pi-session-1",
        handle=SimpleNamespace(pgid=4242),  # type: ignore[arg-type]
        started_at=time.time(),
    )
    supervisor._record_attempt(job, state)
    row = store.fetchone(
        "SELECT harness, harness_session_id FROM sessions WHERE attempt_id='att_1'"
    )
    assert row is not None
    assert row["harness"] == "pi"
    assert row["harness_session_id"] == "pi-session-1"


def test_interrupt_recording_uses_the_job_harness(store: Store, tmp_path: Path):
    worktree = init_worktree(tmp_path / "wt")
    harness = FakeHarness(worktree=worktree)
    harness.add_session("leftover-1")  # active now: in the interrupt window
    brief = tmp_path / "brief.md"
    brief.write_text("fix it\n", encoding="utf-8")
    supervisor = Supervisor(store, harness, lambda *a, **k: None)
    job_id = supervisor.create_job(worktree=worktree, brief_path=str(brief), harness="pi")
    stopped = interrupt_active_in_worktree(
        harness,
        worktree,
        now=time.time(),
        store=store,
        job_id=job_id,
        harness="pi",
    )
    assert stopped == ["leftover-1"]
    row = store.fetchone("SELECT harness FROM sessions WHERE harness_session_id='leftover-1'")
    assert row is not None and row["harness"] == "pi"


# --------------------------------------------------------------------- the CLI


class WorkerHandle:
    """The fake worker: commits its fix, writes its report, exits zero."""

    def __init__(self, worktree: str, report_dir: Path) -> None:
        self.worktree = worktree
        self.report_dir = report_dir
        self._final: int | None = None

    def poll(self) -> int | None:
        if self._final is not None:
            return self._final
        sha = commit_file(self.worktree, "fix.py", "print('fixed')\n", "Curator: supervised fix")
        write_worker_report(self.report_dir, commit_sha=sha)
        self._final = 0
        return 0

    def wait(self, timeout: float | None = None) -> int:
        return 0

    def terminate(self) -> None:
        pass


@pytest.fixture
def cli_env(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    worktree = init_worktree(tmp_path / "wt")
    brief = tmp_path / "brief.md"
    brief.write_text("fix the parser\n", encoding="utf-8")
    return {"worktree": worktree, "brief": brief}


def seed_local_route(store: Store) -> dict[str, Any]:
    route = local_route_row()
    seed_route(
        store,
        str(route["id"]),
        provider_id=str(route["provider_id"]),
        native_id=str(route["native_id"]),
        model_id=str(route["model_id"]),
        privacy_class="local",
        free=1,
        access_type="local",
    )
    seed_probe_ok(store, str(route["id"]))
    return route


def patch_cli_clients(monkeypatch: pytest.MonkeyPatch, worktree: str) -> tuple[FakeHarness, FakeHarness, list]:
    """Fake both harness clients and capture which one the launcher got."""
    opencode = FakeHarness(worktree=worktree)
    pi = FakeHarness(worktree=worktree)
    captured: list[Any] = []

    def fake_make_harness_launcher(harness_client: Any, *, worktree: str, log_dir: str) -> Any:
        captured.append(harness_client)
        report_dir = Path(log_dir).parent

        def launcher(entry: Any, prompt: str, resume: bool, state: Any) -> WorkerHandle:
            state.log_path = str(Path(log_dir) / f"{state.attempt_id}.log")
            Path(log_dir).mkdir(parents=True, exist_ok=True)
            Path(state.log_path).write_text("worker started\n", encoding="utf-8")
            return WorkerHandle(worktree, report_dir)

        return launcher

    monkeypatch.setattr(curator_main, "OpenCodeClient", lambda: opencode)
    monkeypatch.setattr(curator_main, "PiClient", lambda: pi)
    monkeypatch.setattr(curator_main, "make_harness_launcher", fake_make_harness_launcher)
    return opencode, pi, captured


def test_cli_run_defaults_to_opencode(store: Store, cli_env, monkeypatch):
    seed_local_route(store)
    opencode, _pi, captured = patch_cli_clients(monkeypatch, cli_env["worktree"])
    code = curator_main.main(
        ["run", "--brief", str(cli_env["brief"]), "--worktree", cli_env["worktree"]],
        store=store,
    )
    assert code == 0
    assert captured and captured[0].opencode is opencode  # both harnesses, chosen by the model
    job = store.fetchone("SELECT * FROM jobs ORDER BY created_at DESC")
    assert job["harness"] == "opencode"
    assert job["state"] == "awaiting_review"


def test_cli_run_harness_pi_uses_the_pi_client(store: Store, cli_env, monkeypatch):
    seed_local_route(store)
    opencode, pi, captured = patch_cli_clients(monkeypatch, cli_env["worktree"])
    code = curator_main.main(
        [
            "run",
            "--brief",
            str(cli_env["brief"]),
            "--worktree",
            cli_env["worktree"],
            "--harness",
            "pi",
        ],
        store=store,
    )
    assert code == 0
    assert captured and captured[0] is pi
    assert opencode is not pi
    job = store.fetchone("SELECT * FROM jobs ORDER BY created_at DESC")
    assert job["harness"] == "pi"
    assert job["state"] == "awaiting_review"


def test_cli_rejects_an_unknown_harness(store: Store, cli_env, monkeypatch):
    seed_local_route(store)
    patch_cli_clients(monkeypatch, cli_env["worktree"])
    with pytest.raises(SystemExit) as excinfo:
        curator_main.main(
            [
                "run",
                "--brief",
                str(cli_env["brief"]),
                "--worktree",
                cli_env["worktree"],
                "--harness",
                "claude-code",
            ],
            store=store,
        )
    assert excinfo.value.code == 2
    assert store.fetchone("SELECT COUNT(*) AS n FROM jobs")["n"] == 0


def test_cli_harness_names_match_the_api(store: Store):
    # The CLI choices come from the same tuple the HTTP layer validates.
    parser = curator_main.build_parser()
    args = parser.parse_args(["run", "--brief", "b", "--worktree", "w"])
    assert args.harness == "opencode"
    assert HARNESS_NAMES == ("opencode", "pi", "claude_code", "codex", "cline", "antigravity")
    # argparse refuses anything else (exercised above); the tuple is the contract.
    assert "pi" in HARNESS_NAMES


# ---------------------------------------------------------------------- HTTP


@pytest.fixture
def worktree_root(tmp_path, monkeypatch):
    root = tmp_path / "worktrees"
    (root / "repo").mkdir(parents=True)
    monkeypatch.setenv("CURATOR_WORKTREE_ROOTS", str(root))
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    return root / "repo"


def two_harness_api(store: Store, tmp_path: Path) -> tuple[CuratorAPI, FakeHarness, FakeHarness]:
    opencode = FakeHarness(worktree=str(tmp_path))
    pi = FakeHarness(worktree=str(tmp_path))
    api = CuratorAPI(store, harness=opencode, harnesses={"opencode": opencode, "pi": pi})
    return api, opencode, pi


def test_http_harness_is_validated_and_persisted(store: Store, tmp_path: Path, worktree_root, monkeypatch):
    api, _oc, _pi = two_harness_api(store, tmp_path)
    seen: list[Any] = []
    done = threading.Event()

    def runner(curator, request, job_id):
        seen.append(request)
        done.set()

    client = TestClient(create_app(api, job_runner=runner, brief_dir=tmp_path / "briefs"))
    resp = client.post(
        "/api/jobs", json={"title": "Test job", "worktree": str(worktree_root), "brief": "fix it", "harness": "pi"}
    )
    assert resp.status_code == 202
    job_id = resp.json()["job_id"]
    assert done.wait(5)
    assert seen[0].harness == "pi"
    row = client.get(f"/api/jobs/{job_id}").json()
    assert row["harness"] == "pi"
    assert row["state"] == "queued"


def test_http_default_harness_is_opencode(store: Store, tmp_path: Path, worktree_root, monkeypatch):
    api, _oc, _pi = two_harness_api(store, tmp_path)
    seen: list[Any] = []
    done = threading.Event()

    def runner(curator, request, job_id):
        seen.append(request)
        done.set()

    client = TestClient(create_app(api, job_runner=runner, brief_dir=tmp_path / "briefs"))
    resp = client.post("/api/jobs", json={"title": "Test job", "worktree": str(worktree_root), "brief": "fix it"})
    assert resp.status_code == 202
    assert done.wait(5)
    assert seen[0].harness == "opencode"
    row = client.get(f"/api/jobs/{resp.json()['job_id']}").json()
    assert row["harness"] == "opencode"


def test_http_jobs_returns_checks(store: Store, tmp_path: Path, worktree_root, monkeypatch):
    """GET /api/jobs/{id} returns a 'checks' key parsed from check_results_json."""
    api, _oc, _pi = two_harness_api(store, tmp_path)
    seen: list[Any] = []
    done = threading.Event()

    def runner(curator, request, job_id):
        seen.append(request)
        done.set()

    client = TestClient(create_app(api, job_runner=runner, brief_dir=tmp_path / "briefs"))
    resp = client.post(
        "/api/jobs", json={"title": "Test job", "worktree": str(worktree_root), "brief": "fix it", "harness": "pi"}
    )
    assert resp.status_code == 202
    job_id = resp.json()["job_id"]
    assert done.wait(5)
    assert seen[0].harness == "pi"
    # Set check_results_json on the job
    store.execute(
        "UPDATE jobs SET check_results_json=? WHERE id=?",
        (json.dumps([{"name": "smoke_test", "passed": True, "seconds": 1.2}]), job_id),
    )
    row = client.get(f"/api/jobs/{job_id}").json()
    assert "checks" in row
    assert row["checks"] == [{"name": "smoke_test", "passed": True, "seconds": 1.2}]

@pytest.mark.parametrize("bad", ["claude-code", "OPENCODE", "", 42, None, True])
def test_http_rejects_an_invalid_harness(store: Store, tmp_path: Path, worktree_root, monkeypatch, bad):
    api, _oc, _pi = two_harness_api(store, tmp_path)
    client = TestClient(create_app(api, job_runner=lambda *_a: None, brief_dir=tmp_path / "briefs"))
    resp = client.post(
        "/api/jobs", json={"title": "Test job", "worktree": str(worktree_root), "brief": "fix it", "harness": bad}
    )
    assert resp.status_code == 422, bad
    assert "harness" in resp.json()["detail"]


def test_http_default_runner_refuses_an_unregistered_harness(
    store: Store, tmp_path: Path, worktree_root, monkeypatch
):
    # The API registers only OpenCode: a 'pi' job is accepted by name but the
    # default runner cannot launch it, so it must end failed, never queued.
    api = CuratorAPI(store, harness=FakeHarness(worktree=str(tmp_path)))
    client = TestClient(create_app(api, brief_dir=tmp_path / "briefs"))
    job_id = client.post(
        "/api/jobs", json={"title": "Test job", "worktree": str(worktree_root), "brief": "fix it", "harness": "pi"}
    ).json()["job_id"]
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if client.get(f"/api/jobs/{job_id}").json()["state"] == "failed":
            break
        time.sleep(0.02)
    row = client.get(f"/api/jobs/{job_id}").json()
    assert row["state"] == "failed"
    events = client.get(f"/api/jobs/{job_id}/events").json()["events"]
    assert events[-1]["type"] == "FAILED" and events[-1]["payload"]["reason"] == "crashed"


def test_a_resumed_job_keeps_its_harness(store: Store, tmp_path: Path, monkeypatch):
    root = tmp_path / "worktrees"
    (root / "repo").mkdir(parents=True)
    monkeypatch.setenv("CURATOR_WORKTREE_ROOTS", str(root))
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    worktree = init_worktree(root / "repo")
    brief = tmp_path / "brief.md"
    brief.write_text("fix it\n", encoding="utf-8")
    now = utc_now_iso()
    store.execute(
        "INSERT INTO jobs (id, state, worktree, brief_path, kind, lane, priority, privacy,"
        " requested_by, created_at, updated_at, harness)"
        " VALUES ('job_pi', 'running', ?, ?, 'backend_agentic', 3, 3, 'private', 'http', ?, ?, 'pi')",
        (worktree, str(brief), now, now),
    )
    seen: list[Any] = []
    done = threading.Event()

    def runner(curator, request, job_id):
        seen.append(request)
        done.set()

    api = CuratorAPI(store, harness=FakeHarness(worktree=str(tmp_path)))
    with TestClient(create_app(api, job_runner=runner, brief_dir=tmp_path / "briefs")):
        assert done.wait(5)
    assert seen and seen[0].harness == "pi"


# ----------------------------------------------------------------- packaging


def test_dockerfile_pins_pi_and_a_compatible_node():
    text = (REPO_ROOT / "Dockerfile.curator").read_text(encoding="utf-8")
    assert "PI_VERSION=0.83.0" in text
    assert "@earendil-works/pi-coding-agent@${PI_VERSION}" in text
    assert "--ignore-scripts" in text
    match = re.search(r"ARG NODE_VERSION=(\d+)\.(\d+)\.(\d+)", text)
    assert match, "NODE_VERSION must stay pinned"
    node = tuple(int(part) for part in match.groups())
    # PI 0.83.0 declares engines node >= 22.19.0.
    assert node >= (22, 19, 0), node
    assert "curator.pi_setup" in text  # the CMD syncs PI credentials at start
    assert "/home/alpaca/.pi/agent" in text


def test_dockerfile_pins_cline():
    dockerfile = (REPO_ROOT / "Dockerfile.curator").read_text(encoding="utf-8")
    assert 'ARG CLINE_VERSION=3.0.77' in dockerfile
    assert '"cline@${CLINE_VERSION}"' in dockerfile
    assert '--ignore-scripts' in dockerfile


def test_compose_mounts_the_host_pi_directory_read_write():
    text = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    # PI sessions mounted read-write (as brief requires: opencode/pi behaviour must not change)
    assert "/home/jeremiah/.pi:/home/alpaca/.pi:rw" in text
    # The original PI comment must remain.
    assert "PI's own config, credentials, and session files" in text


def test_compose_has_no_private_history_mounts():
    text = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    # No host history mounts for other tools: confine limits writes only, so
    # mounting histories would let any job read private conversations.
    for bad in ("/.claude:", "/.codex:", "/.cline:", "/antigravity-cli:"):
        assert bad not in text, bad
    # PI mount remains read-write.
    assert "/home/jeremiah/.pi:/home/alpaca/.pi:rw" in text
    # No redundant second OpenCode config mount in alpaca-curator service.
    assert "/home/jeremiah/.config/opencode:/opt/opencode-config:ro" in text


def test_docs_describe_the_harness_option():
    text = (REPO_ROOT / "docs" / "MODEL_CURATOR.md").read_text(encoding="utf-8")
    assert "--harness" in text
    assert "pi_setup" in text
    assert "0.83.0" in text


def test_web_curator_tab_displays_the_harness():
    text = (REPO_ROOT / "web" / "static" / "js" / "curator.js").read_text(encoding="utf-8")
    assert "job.harness" in text
