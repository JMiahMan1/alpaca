"""The service all jobs share is never started without the shell that confines them."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from curator import harness, opencode_setup


def test_the_first_opencode_call_already_has_the_confining_shell(tmp_path, monkeypatch):
    wrapper = tmp_path / "bin" / "curator-confine"
    monkeypatch.setenv("CURATOR_CONFINE_SHELL", str(wrapper))
    monkeypatch.setenv("SHELL", "/bin/bash")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(opencode_setup, "HOST_AUTH", tmp_path / "none.json")
    monkeypatch.setattr(opencode_setup, "HOST_CONFIG", tmp_path / "none", raising=False)
    monkeypatch.setattr(opencode_setup, "prepare_ssh", lambda home: None)
    monkeypatch.setattr(opencode_setup, "local_models", lambda url: [])
    monkeypatch.setattr(opencode_setup, "sync_local_opencode_models", lambda *a, **k: None)
    seen = []
    monkeypatch.setattr(opencode_setup, "connect_zen_key", lambda *a, **k: seen.append(os.environ["SHELL"]) or "ok")
    opencode_setup.main()
    assert seen == [str(wrapper)]


@pytest.mark.skipif(sys.platform != "linux", reason="reads /proc")
@pytest.mark.parametrize(("started_with", "ended"), [("/bin/bash", True), (None, True), ("/the/confining/shell", False)])
def test_a_service_with_another_shell_is_replaced_at_the_start(tmp_path, monkeypatch, started_with, ended):
    env = {key: value for key, value in os.environ.items() if key != "SHELL"}
    if started_with:
        env["SHELL"] = started_with
    service = subprocess.Popen(["sleep", "60"], env=env)
    try:
        note = tmp_path / "service.json"
        note.write_text(json.dumps({"pid": service.pid, "url": "http://127.0.0.1:9"}))
        monkeypatch.setattr(harness, "SERVICE_JSON_PATH", note)
        monkeypatch.setattr(harness, "_process_alive", lambda pid: service.poll() is None)
        monkeypatch.setenv("SHELL", "/the/confining/shell")
        assert harness.replace_unconfined_service() is ended
        assert (service.poll() is not None) is ended
    finally:
        service.kill()
        service.wait()
