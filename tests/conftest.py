"""Shared test configuration for the alpaca suite.

Before this file the suite had no conftest at all, which produced three
problems worth fixing here:

1. Four external facilities are optional - `node`, `numpy`, a Docker daemon
   and Playwright browsers - and each is gated by an ad-hoc ``skipif`` in
   whichever file happened to need it. When one is missing those tests skip
   silently, so a green run does not mean what it looks like. ``missing_facilities``
   turns that into a visible line in the pytest header.
2. Nothing stopped a test from opening a real socket, so an offline test that
   accidentally reached the running stack could hang, or worse, pass because a
   service happened to be up. ``no_network`` makes that impossible for
   everything not marked ``live``.
3. The flask client and the router-directory isolation fixture were copy-pasted
   into three files each.
"""

from __future__ import annotations

import os
import shutil
import socket
import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

# The suite also runs inside containers that carry the addresses of the live services. The
# guard below ends with each test, but a background thread may send its request a moment
# later: that way a test put the live proxy into benchmark mode and nobody got an answer.
# Nothing listens on port 9. Live tests use ALPACA_PROXY_URL and ALPACA_BASE_URL instead.
for _name in ("PROXY_URL", "LLAMA_SERVER_URL", "PRISM_SERVER_URL", "SD_SERVER_URL", "ALPACA_WEB_URL",
              "ALPACA_AUDIO_URL", "AUDIO_SERVER_URL"):
    if os.environ.get(_name):
        os.environ[_name] = "http://127.0.0.1:9"
os.environ["PROXY_URL"] = "http://127.0.0.1:9"

# The same for the OpenCode service. Curator's own jobs run this suite beside the live Curator, and
# every test that starts a server ended "abandoned" sessions there: the reviews that were at work
# (Dec 2026: 2,000 interrupts in an hour, and every reviewer seemed to refuse).
os.environ["OPENCODE_BIN"] = "/nonexistent/opencode"
# Nor may they replace the shell that confines the jobs of the live Curator.
os.environ["CURATOR_CONFINE_SHELL"] = "/tmp/curator-confine-of-a-test"

# Not set here on purpose: filled in by the tests, it hid that jobs need a default (Dec 25, 2026).
os.environ.pop("CURATOR_STEP_SIZE", None)

# Facilities a test file can be skipped on, reported in the header so a skipped
# count is never mistaken for coverage.
OPTIONAL_FACILITIES: dict[str, tuple[str, str]] = {
    "node": ("node", "executes arcade.js / dashboard.js slices"),
    "numpy": ("numpy", "voice_clone + imageops tests"),
    "docker": ("docker", "sandbox container execution"),
    "playwright": ("playwright", "live browser tests (also needs browsers installed)"),
    "sharedllm": ("../SharedLLM", "cross-repo contract tests"),
}


def _facility_available(name: str) -> bool:
    if name == "node":
        return shutil.which("node") is not None
    if name == "docker":
        try:
            import docker  # noqa: F401
            from docker import DockerClient

            DockerClient().ping()
        except Exception:
            return False
        return True
    if name == "playwright":
        try:
            import playwright  # noqa: F401
        except Exception:
            return False
        return True
    if name == "sharedllm":
        root = os.environ.get("SHAREDLLM_ROOT") or (REPO_ROOT.parent / "SharedLLM")
        return (Path(root) / "services" / "gateway" / "agent_loop.py").is_file()
    try:
        __import__(name)
    except Exception:
        return False
    return True


def missing_facilities() -> dict[str, str]:
    """Optional facilities this machine cannot provide, for the pytest header."""
    return {name: why for name, (_, why) in OPTIONAL_FACILITIES.items() if not _facility_available(name)}


def pytest_report_header(config: pytest.Config) -> list[str]:
    lines: list[str] = []
    web = os.environ.get("ALPACA_BASE_URL", "http://localhost:5000")
    proxy = os.environ.get("ALPACA_PROXY_URL", "http://localhost:11434")
    lines.append(f"live target: dashboard {web} | proxy {proxy} (override with ALPACA_BASE_URL / ALPACA_PROXY_URL)")
    absent = missing_facilities()
    if not absent:
        lines.append("optional facilities: all present")
    else:
        detail = ", ".join(f"{name} (for {OPTIONAL_FACILITIES[name][1]})" for name in sorted(absent))
        lines.append(f"optional facilities MISSING - tests needing these will skip: {detail}")
        lines.append("  install what you need to cover them; a skip is not coverage")
    return lines


@pytest.fixture(autouse=True)
def party_devices_ready(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Party tests drive rooms directly, with no device polling: count every device as ready.

    Each screen otherwise waits for every connected device to report it is on it (and for the
    host's line to be made), which is what ``party_gate`` tests check.
    """
    if request.node.get_closest_marker("party_gate") or "party" not in request.node.module.__name__:
        return
    try:
        from arcade import party
    except Exception:
        return
    monkeypatch.setattr(party, "_ready_devices", lambda room, now: [])
    monkeypatch.setattr(party, "_make_line_for_the_gate",
                        lambda room, key: room["gate"].__setitem__("line_ready", True))
    monkeypatch.setattr(party, "GO_LEAD_S", 0.0)
    # ...and writing/voting open as the screen goes (the host "asks" instantly).
    original_open = party._open_phase_unlocked
    monkeypatch.setattr(party, "_open_phase_unlocked",
                        lambda room, at: (room.pop("await_tv_open", None), original_open(room, time.time()))[-1])


@pytest.fixture(autouse=True)
def wangp_backend_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """The WanGP render host is a separate service; tests never reach a real one.

    Tests that exercise the WanGP path replace these two with fakes of their own.
    """
    module = sys.modules.get("wangp_backend")
    if module is None:
        try:
            import wangp_backend as module
        except ImportError:
            return

    async def _off():
        return False

    async def _none():
        return []

    monkeypatch.setattr(module, "available", _off)
    monkeypatch.setattr(module, "video_catalog", _none)


@pytest.fixture(autouse=True)
def ai_plays_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Computer players pace themselves for people watching; tests play at once
    (they pace only when a test puts a TV on the room)."""
    try:
        from arcade import jubilee
    except Exception:
        return
    monkeypatch.setattr(jubilee, "AI_PACE_WHEN", "tv")


@pytest.fixture(autouse=True)
def fresh_room_codes() -> None:
    """Room codes picked in one test are not held against the next (presence)."""
    try:
        from arcade import presence
    except Exception:
        return
    presence._reset_for_tests()


@pytest.fixture(autouse=True)
def no_running_opencode_server(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Curator's own machine has an OpenCode server at work: a test never finds it."""
    monkeypatch.setattr("curator.harness.SERVICE_JSON_PATH", tmp_path / "no-service.json")


@pytest.fixture(autouse=True)
def family_results_of_their_own(tmp_path):
    """Every finished match is kept: a test's matches stay in the test."""
    results = pytest.importorskip("arcade.results")
    results.set_db_path(str(tmp_path / "results.db"))
    yield
    results.flush()
    results.set_db_path(None)


@pytest.fixture(autouse=True)
def no_network(request: pytest.FixtureRequest) -> None:
    """Fail fast instead of hanging if a non-live test opens a socket.

    Tests that legitimately need the running stack are marked ``live`` and opt
    out. Mocked transports (httpx.MockTransport, Flask test_client) never reach
    a socket, so this only catches real network access.
    """
    if request.node.get_closest_marker("live"):
        # A generator fixture must yield even when it does nothing:
        # pytest-asyncio rejects one that returns ("did not yield a value"),
        # which broke every live test.
        yield
        return

    # Tests that start their own service on this machine talk to it, and only to it.
    own_service = request.node.get_closest_marker("own_service") is not None
    real_socket = socket.socket

    class _BlockedSocket(real_socket):  # type: ignore[misc, valid-type]
        def connect(self, *a, **k):
            if own_service and a and isinstance(a[0], tuple) and a[0][0] == "127.0.0.1":
                return super().connect(*a, **k)
            raise RuntimeError(
                f"{request.node.nodeid} opened a network connection but is not marked `live`. "
                "Use a mock transport, or mark the test @pytest.mark.live if it really "
                "needs the running stack."
            )

        connect_ex = connect

    socket.socket = _BlockedSocket  # type: ignore[misc]
    try:
        yield
    finally:
        socket.socket = real_socket  # type: ignore[misc]


@pytest.fixture(autouse=True)
def every_local_model_may_be_used(monkeypatch):
    """The proxy of the tests never answers, and then Curator uses no local model at all.

    Tests about something else see every local route; test_curator_look.py asks the real question.
    """
    for name in ("curator.supervisor", "curator.reviewer"):
        if name in sys.modules:
            monkeypatch.setattr(sys.modules[name], "household_chat_models", lambda: None)


@pytest.fixture(autouse=True)
def _own_temp_folder(tmp_path_factory, monkeypatch):
    """Review folders are named after the job, and many tests use the same job name.

    Side by side they deleted each other's folder, and the review then saw an empty change.
    """
    import tempfile

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path_factory.mktemp("temp")))


# A failed test leaves a note on the GitHub check (file, line, reason). Curator reads those notes
# to tell a job what to repair; the full log can only be read with a login.
def _github_note(report):
    def plain(text, *more):
        for a, b in (("%", "%25"), ("\r", "%0D"), ("\n", "%0A"), *more):
            text = text.replace(a, b)
        return text

    crash = getattr(report.longrepr, "reprcrash", None)
    path, line = report.nodeid.split("::")[0], (report.location[1] or 0) + 1
    reason = f"{report.nodeid}\n{crash.message if crash else report.longrepr}"[:1500]
    return f"::error file={plain(path, (':', '%3A'), (',', '%2C'))},line={line}::{plain(reason)}"


def pytest_terminal_summary(terminalreporter):
    if os.environ.get("GITHUB_ACTIONS") != "true":
        return
    # GitHub keeps ten notes for a step.
    for report in [*terminalreporter.stats.get("error", []), *terminalreporter.stats.get("failed", [])][:10]:
        terminalreporter.write_line(_github_note(report))
