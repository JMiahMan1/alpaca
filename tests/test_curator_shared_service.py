"""One OpenCode service serves all jobs: no command may end it, only Curator after a long silence."""
from __future__ import annotations

import json
import subprocess
import threading
from pathlib import Path

import pytest

import curator.harness as harness
from curator.harness import CommandResult, OpenCodeClient
from tests.test_curator_harness_direct_api import _start_server, _write_service_json


def _recording_binary(tmp_path: Path) -> tuple[str, Path]:
    """A stand-in for opencode that writes down how it was started."""
    out = tmp_path / "started.json"
    binary = tmp_path / "opencode"
    binary.write_text(
        "#!/usr/bin/env python3\nimport json, os, sys\nsys.stdin.read()\n"
        f"json.dump([sys.argv[1:], os.environ.get('OPENCODE_SERVER_PASSWORD')], open({str(out)!r}, 'w'))\n"
    )
    binary.chmod(0o755)
    return str(binary), out


def test_jobs_and_probes_connect_without_the_right_to_replace_the_service(monkeypatch, tmp_path):
    from curator import probes

    httpd, _ = _start_server("secret")
    try:
        monkeypatch.setattr(harness, "SERVICE_JSON_PATH", _write_service_json(tmp_path, httpd))
        binary, out = _recording_binary(tmp_path)
        monkeypatch.setattr(harness, "OPENCODE_BIN", binary)
        client = OpenCodeClient(binary=binary)
        address = f"http://127.0.0.1:{httpd.server_port}"
        starts = {
            "job": lambda: client.run("p/m", "hello", cwd=str(tmp_path), log_path=str(tmp_path / "log")).wait(timeout=20),
            "probe": lambda: client.probe("p/m", "hello", cwd=str(tmp_path), timeout=20),
            "one line probe": lambda: probes._run_cli_probe("p/m", "hello", 20, str(tmp_path)),
        }
        for name, start in starts.items():
            out.unlink(missing_ok=True)
            start()
            argv, password = json.loads(out.read_text())
            assert argv[:3] == ["run", "--server", address], name
            assert password == "secret" and "secret" not in argv, name
    finally:
        httpd.shutdown()


def test_interrupt_and_delete_start_no_program(monkeypatch, tmp_path):
    httpd, _ = _start_server("secret")
    try:
        monkeypatch.setattr(harness, "SERVICE_JSON_PATH", _write_service_json(tmp_path, httpd))
        asked = []
        monkeypatch.setattr(harness, "_direct_api_result",
                            lambda method, path, *, body=None: asked.append((method, path)) or CommandResult([], 0, "{}", ""))
        client = OpenCodeClient(runner=lambda *a, **k: (_ for _ in ()).throw(AssertionError("cli used")), binary="opencode")
        assert client.interrupt_session("ses_1", cwd=str(tmp_path)) is True
        assert client.delete_session("ses_1", cwd=str(tmp_path)) is True
        assert asked == [("POST", "/api/session/ses_1/interrupt"), ("DELETE", "/api/session/ses_1")]
    finally:
        httpd.shutdown()


@pytest.mark.parametrize("silent_s, answers, replaced", [(60, False, False), (200, False, True), (200, True, False)])
def test_only_a_long_silence_replaces_the_service(monkeypatch, tmp_path, silent_s, answers, replaced):
    victim = subprocess.Popen(["sleep", "60"])
    threading.Thread(target=victim.wait, daemon=True).start()  # no zombie: it must count as gone
    started = []
    try:
        service = tmp_path / "service.json"
        service.write_text(json.dumps({"pid": victim.pid, "url": "http://127.0.0.1:9", "password": "x"}))
        monkeypatch.setattr(harness, "SERVICE_JSON_PATH", service)
        monkeypatch.setattr(harness, "ensure_opencode_server", lambda **k: started.append(1))
        monkeypatch.setitem(harness._service_silence, "since", 0.0)

        def ask(method, path, *, body=None):
            if answers and path == "/api/info":
                return CommandResult([], 0, "{}", "")
            raise RuntimeError("try again in a moment: opencode server answer was slow")

        monkeypatch.setattr(harness, "_direct_api_result", ask)
        client = OpenCodeClient(binary="opencode")
        clock = [1000.0]
        monkeypatch.setattr(harness._service_kept_silent, "__defaults__", (lambda: clock[0],))
        for _ in range(5):  # many slow answers in a short time prove nothing
            with pytest.raises(RuntimeError):
                client.api_get("/api/session/s/message", cwd=str(tmp_path))
        assert harness._process_alive(victim.pid)
        clock[0] += silent_s
        with pytest.raises(RuntimeError):
            client.api_get("/api/session/s/message", cwd=str(tmp_path))
        assert harness._process_alive(victim.pid) is not replaced
        assert bool(started) is replaced
    finally:
        victim.kill()
