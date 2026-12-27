"""Which words were heard, and which take of a line is the best."""

import json
import socket
import threading

import numpy as np
import pytest

import audio_edit
import listening


def test_words_are_compared_as_they_are_spoken():
    told = listening.compared("(laugh) Well, I'm coming home - it's a long-lost road.", "well i\u2019m coming home it's a long road tonight")
    assert told == {"words": 9, "heard": 8, "more": 1, "missing": ["lost"]}
    assert listening.compared("[Verse 1]\nHome", "home")["words"] == 1


SOUND = {"seconds": 4.0, "hz": 120.0, "moves": 9.0, "pause": .3}


@pytest.mark.parametrize("worse", [
    {"words": {"words": 10, "heard": 8, "more": 0}}, {"same": .6}, {"sound": {**SOUND, "pause": 2.0}}, {"sound": {**SOUND, "moves": 1.0}},
    {"sound": {**SOUND, "hz": 200.0}}, {"sound": {**SOUND, "seconds": 1.5}},
])
def test_every_fault_counts_against_a_take(worse):
    good = {"words": {"words": 10, "heard": 10, "more": 0}, "sound": SOUND, "same": .95, "own_hz": 120.0}
    assert listening.fault(**good) == 0 < listening.fault(**{**good, **worse})


@pytest.fixture
def takes(monkeypatch, tmp_path):
    heard = {"a.wav": "good evening", "b.wav": "good morning", "c.wav": "hello"}
    for name in (*heard, "voice.wav"):
        (tmp_path / name).write_bytes(name.encode())
    monkeypatch.setattr(listening, "LISTENER", "here:1")
    monkeypatch.setattr(listening, "hear", lambda sound: heard[sound.decode()])
    monkeypatch.setattr(listening, "alive", lambda path: SOUND)
    monkeypatch.setattr(listening, "_person", lambda path: None)
    monkeypatch.setattr(listening, "ProcessPoolExecutor", _Here)
    return tmp_path


class _Here:
    def __init__(self, **_):
        self.map = map

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


ORDER = {"voices": {"Ann": "voice.wav"}, "lines": [{"speaker": "Ann", "text": "Good morning!", "takes": ["a.wav", "b.wav"]}, {"speaker": "Ann", "text": "Hello, you.", "takes": ["c.wav"]}]}


def test_the_take_with_the_right_words_wins_and_missing_words_are_told(takes):
    found = listening.choose(ORDER, takes)
    assert found["warnings"] == [] and [one["take"] for one in found["lines"]] == [1, 0]
    assert found["lines"][0]["heard"] == 2 and found["lines"][1]["missing"] == ["you"]


def test_without_speech_recognition_a_take_is_still_chosen(takes, monkeypatch):
    def away(sound):
        raise ConnectionRefusedError("nobody listens")

    monkeypatch.setattr(listening, "hear", away)
    found = listening.choose(ORDER, takes)
    assert [one["take"] for one in found["lines"]] == [0, 0] and "words" not in found["lines"][0]
    assert "nobody listens" in found["warnings"][0] and json.dumps(found)


@pytest.mark.own_service
def test_a_long_song_is_heard_in_pieces(monkeypatch):
    server = socket.create_server(("127.0.0.1", 0))
    sizes = []

    def listen():
        for number in range(3):
            line, _ = server.accept()
            with line, line.makefile("rb") as asked:
                size = 0
                while True:
                    head = json.loads(asked.readline())
                    size += len(asked.read(head.get("payload_length") or 0))
                    if head["type"] == "audio-stop":
                        break
                sizes.append(size)
                data = json.dumps({"text": f"piece {number}"}).encode()
                line.sendall(json.dumps({"type": "transcript", "data_length": len(data)}).encode() + b"\n" + data)

    threading.Thread(target=listen, daemon=True).start()
    monkeypatch.setattr(listening, "LISTENER", f"127.0.0.1:{server.getsockname()[1]}")
    sound = audio_edit.flac_of(np.zeros(8000 * 45, dtype=np.float32), 8000)
    assert listening.hear(sound) == "piece 0 piece 1 piece 2"
    assert sizes == [640000, 640000, 160000]


def test_a_number_is_the_same_word_whether_it_is_written_in_digits_or_letters():
    said = "It is seventy two degrees. The dentist is at ten, piano at four thirty, and one hundred and five people paid two thousand dollars."
    assert listening.compared(said, "It is 72 degrees. The dentist is at 10, piano at 4:30, and 100 and 5 people paid $2,000 dollars.")["missing"] == []
    assert listening.plain("at 10:00") == ["at", "ten"] and listening.plain("1,234") == ["one", "thousand", "two", "hundred", "thirty", "four"]
    assert listening.compared("seventy two", "73")["missing"] == ["two"]
