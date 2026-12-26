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


def _orders(monkeypatch, done):
    """A studio whose orders are busy once and then answer with ``done``."""
    asked, looks = [], iter([{"status": "running"}, done])

    def call(path, data=None, content_type="application/json"):
        if data is None:
            assert path == "/api/audio/music/jobs/j1"
            return {"job": {"id": "j1", **next(looks)}}
        asked.append((path, json.loads(data)))
        return {"job": {"id": "j1", "status": "queued"}}

    monkeypatch.setattr(studio, "_call", call)
    monkeypatch.setattr(studio, "ASK_AGAIN_S", 0)
    return asked


def test_a_song_is_ordered_and_waited_for(folder, monkeypatch):
    (folder / "words.txt").write_text("[Verse]\nHome again")
    asked = _orders(monkeypatch, {"status": "done", "audio_b64": CODED})
    assert studio.main(["song", "folk", "song.wav", "--lyrics", "@words.txt", "--seconds", "90"]) == 0
    assert asked == [("/api/audio/music/jobs", {"prompt": "folk", "lyrics": "[Verse]\nHome again", "duration_s": 90})]
    assert (folder / "song.wav").read_bytes() == b"result"


def test_the_sheet_music_of_a_song_lands_in_a_folder(folder, monkeypatch, capsys):
    (folder / "coming-home.wav").write_bytes(b"sound")
    report = {"key": "G", "beats_with_the_written_chord_percent": 97}
    asked = _orders(monkeypatch, {"status": "done", "files": {"song.mid": CODED, "sheet.html": CODED}, "meta": {"report": report}})
    assert studio.main(["sheets", "coming-home.wav", "sheets"]) == 0
    assert asked[0][1]["change"] == "sheets" and asked[0][1]["title"] == "Coming Home"
    assert base64.b64decode(asked[0][1]["source_b64"]) == b"sound"
    assert sorted(file.name for file in (folder / "sheets").iterdir()) == ["sheet.html", "song.mid"]
    assert '"beats_with_the_written_chord_percent": 97' in capsys.readouterr().out


def test_people_talk_in_the_voices_that_were_described(folder, monkeypatch, capsys):
    script = "Ann: It is 9:30.\n\nBen: (laugh) Already?"
    asked = _orders(monkeypatch, {"status": "done", "audio_b64": CODED})
    assert studio.main(["talk", script, "talk.wav", "--voice", "Ann=a warm woman", "--voice", "Ben=an old man"]) == 0
    assert asked[0][1]["talk"] == {"speakers": {"Ann": {"how": "a warm woman"}, "Ben": {"how": "an old man"}},
                                   "lines": [{"speaker": "Ann", "text": "It is 9:30."}, {"speaker": "Ben", "text": "(laugh) Already?"}]}
    assert studio.main(["talk", script, "talk.wav", "--voice", "Ann=a warm woman"]) != 0
    assert "line 2 must be" in capsys.readouterr().err


def test_an_order_that_fails_says_why(folder, monkeypatch, capsys):
    _orders(monkeypatch, {"status": "error", "error": "the song engine is away"})
    assert studio.main(["song", "folk", "song.wav"]) != 0
    assert "the song engine is away" in capsys.readouterr().err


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
