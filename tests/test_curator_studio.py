"""The studios as a command for running jobs."""

import base64
import json
from unittest.mock import Mock

import pytest

from curator import studio


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setenv("CURATOR_WORKTREE", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _studio(monkeypatch, answers):
    asked = []

    def call(path, data=None, content_type="application/json"):
        asked.append((path, data, content_type))
        return answers[path]

    monkeypatch.setattr(studio, "_call", call)
    return asked


CODED = base64.b64encode(b"result").decode()


def test_a_picture_is_drawn_with_a_few_step_model_and_saved(folder, monkeypatch, capsys):
    asked = _studio(monkeypatch, {
        "/api/sd/models": {"models": [{"name": "slow-image"}, {"name": "painter-rapid"}]},
        "/api/sd/generate": {"data": [{"b64_json": CODED}]},
    })
    assert studio.main(["picture", "a red boat", "assets/boat.png"]) == 0
    assert (folder / "assets" / "boat.png").read_bytes() == b"result"
    assert json.loads(asked[-1][1])["model"] == "painter-rapid"
    assert "wrote" in capsys.readouterr().out


def test_an_edit_sends_every_picture_and_keeps_the_shape(folder, monkeypatch):
    for name in ("room.png", "chair.png"):
        (folder / name).write_bytes(name.encode())
    asked = _studio(monkeypatch, {
        "/api/sd/models": {"models": ["draw-only", "slow-edit", "edit-rapid"]},
        "/api/sd/edit": {"data": [{"b64_json": CODED}]},
    })
    assert studio.main(["edit", "room.png", "put the chair in", "out.png", "--with", "chair.png"]) == 0
    body = asked[-1][1]
    assert body.count(b"name=\"image\"") == 2
    assert b"edit-rapid" in body
    assert b"auto" in body


def test_a_topic_becomes_a_script_first_but_a_script_is_used_as_it_is(folder, monkeypatch):
    asked = _studio(monkeypatch, {
        "/api/podcast/draft": {"script": "[host_a] Hello.\n[host_b] Hi."},
        "/api/podcast/render": {"data_uri": "data:audio/wav;base64," + CODED},
    })
    assert studio.main(["podcast", "why bread rises", "a.wav"]) == 0
    assert (folder / "a.txt").read_text().startswith("[host_a]")
    (folder / "script.txt").write_text("HOST A: Good morning.\nHOST B: Hello.")
    assert studio.main(["podcast", "@script.txt", "b.wav"]) == 0
    assert [path for path, *_ in asked] == ["/api/podcast/draft", "/api/podcast/render", "/api/podcast/render"]
    assert (folder / "b.wav").read_bytes() == b"result"


@pytest.mark.parametrize("arguments", [
    ["speak", "hello", "../outside.wav"],
    ["speak", "hello", "notes.py"],
    ["speak", "@/etc/hostname", "a.wav"],
    ["read", "/etc/hostname"],
])
def test_only_the_jobs_own_folder_is_read_and_written(folder, monkeypatch, arguments, capsys):
    asked = _studio(monkeypatch, {})
    assert studio.main(arguments) == 1
    assert asked == []
    assert "curator-studio:" in capsys.readouterr().err


def test_every_request_is_background_work(monkeypatch):
    """A job must never make the voice assistant or a person wait."""
    sent = []
    answer = Mock(read=Mock(return_value=b"{}"))
    answer.__enter__ = Mock(return_value=answer)
    answer.__exit__ = Mock(return_value=False)
    monkeypatch.setattr(studio.urllib.request, "urlopen", lambda request, timeout: sent.append(request) or answer)
    studio._post("/api/audio/tts", {})
    assert sent[0].get_header("X-priority") == "low"


def test_only_jobs_that_need_media_hear_about_the_studios():
    assert "curator-studio" in studio.add_studio_instructions("Add a picture to the welcome page")
    assert studio.add_studio_instructions("Fix the retry counter") == ""
    assert studio.add_studio_instructions(None) == ""
