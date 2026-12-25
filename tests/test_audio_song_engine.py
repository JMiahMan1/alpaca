"""The audio server with the song engine: stereo songs, singing, and MusicGen when it is away."""
import base64
import io
import json
import shutil
import sys
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient

import audio_server as audio

pytestmark = pytest.mark.own_service

RATE = 8000


@pytest.fixture
def engine(monkeypatch):
    asked, answer = [], {"status": 200, "level": 0.5}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            order = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            asked.append((self.path, order))
            frames = int(order["duration"] * RATE)
            beat = np.sin(np.arange(frames) / RATE * 2 * np.pi * 220) * answer["level"]
            wav = audio._wav_bytes(np.stack([beat, -beat], axis=1), RATE, False)
            details = {"engine": "ace-step-1.5", "bpm": 100, "lyrics": "[Verse]\nla la", "cards": ["Big", "Small"], "seed": 7}
            self.send_response(answer["status"])
            self.send_header("X-Song", base64.b64encode(json.dumps(details).encode()).decode())
            self.end_headers()
            self.wfile.write(wav if answer["status"] == 200 else b'{"detail": "away"}')

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(audio, "SONG_ENGINE_URL", f"http://127.0.0.1:{server.server_address[1]}")
    monkeypatch.setattr(audio, "_music_worker_task", None, raising=False)
    yield asked, answer
    server.shutdown()


def sound(answer):
    with wave.open(io.BytesIO(base64.b64decode(answer["audio_b64"]))) as wav:
        return wav.getnchannels(), wav.getframerate(), wav.getnframes()


def test_a_clip_is_stereo_and_as_long_as_asked(engine):
    asked, _answer = engine
    with TestClient(audio.app) as client:
        answer = client.post("/api/music", json={"prompt": "calm piano", "duration_s": 4, "seed": 7}).json()
    assert sound(answer) == (2, RATE, 4 * RATE)
    assert asked == [("/v1/audio/music", {"caption": "calm piano", "lyrics": "[Instrumental]", "duration": 10.0, "seed": 7})]
    assert answer["meta"]["engine"] == "ace-step-1.5" and answer["meta"]["device"] == "Big + Small"


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_a_loud_and_a_quiet_song_play_equally_loud_with_headroom(engine):
    peaks = []
    for level in (1.0, 0.5):
        engine[1]["level"] = level
        with TestClient(audio.app) as client:
            answer = client.post("/api/music", json={"prompt": "calm piano", "duration_s": 12}).json()
        with wave.open(io.BytesIO(base64.b64decode(answer["audio_b64"]))) as wav:
            samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
        peaks.append(np.abs(samples / 32768).max())
    assert peaks[0] == pytest.approx(peaks[1], abs=0.02) and max(peaks) <= 0.85


def test_words_are_sung_or_written(engine):
    asked, _answer = engine
    with TestClient(audio.app) as client:
        own = client.post("/api/music", json={"prompt": "folk", "lyrics": "[Verse]\nmorning light", "language": "en"})
        client.post("/api/music", json={"prompt": "folk", "lyrics": "auto"})
        too_long = client.post("/api/music", json={"prompt": "folk", "lyrics": "la " * 3000})
    assert own.json()["meta"]["lyrics"] == "[Verse]\nla la"
    assert [order["lyrics"] for _path, order in asked] == ["[Verse]\nmorning light", ""]
    assert asked[0][1]["vocal_language"] == "en"
    assert too_long.status_code == 400


def test_a_loop_keeps_both_channels(engine):
    with TestClient(audio.app) as client:
        answer = client.post("/api/music", json={"prompt": "beat", "duration_s": 12, "loop": True}).json()
    assert sound(answer)[0] == 2 and answer["meta"]["loop"] is True


def test_musicgen_takes_over_an_instrumental_but_never_a_song_with_words(engine, monkeypatch):
    _asked, answer = engine
    answer["status"] = 503

    async def musicgen():
        raise RuntimeError("musicgen was asked")

    monkeypatch.setattr(audio, "_music_bundle", musicgen)
    with TestClient(audio.app) as client:
        plain = client.post("/api/music", json={"prompt": "calm piano"})
        sung = client.post("/api/music", json={"prompt": "calm piano", "lyrics": "auto"})
    assert "musicgen was asked" in plain.json()["error"]
    assert "song engine could not" in sung.json()["error"]


def test_singing_without_the_engine_is_refused(monkeypatch):
    monkeypatch.setattr(audio, "SONG_ENGINE_URL", "")
    with TestClient(audio.app) as client:
        assert client.post("/api/music", json={"prompt": "folk", "lyrics": "auto"}).status_code == 400


def test_a_piece_that_ends_far_too_early_is_composed_again(monkeypatch):
    """A jingle of 10 seconds lasted 5.7. The next seed is tried, and the longest piece is kept."""
    lengths, seeds = {5: 5.7, 6: 4.0, 7: 9.5}, []

    def engine(order):
        seeds.append(order["seed"])
        piece = np.zeros((10 * RATE, 2), dtype=np.float32)
        piece[: int(lengths[order["seed"]] * RATE)] = 0.3
        return piece, RATE, {"seed": order["seed"]}

    monkeypatch.setattr(audio, "_ask_song_engine", engine)
    samples, rate, details = audio._song_as_long_as_asked({"duration_s": 10, "seed": 5})
    assert seeds == [5, 6, 7] and details["seed"] == 7 and len(samples) >= 9.5 * rate
    lengths[7], seeds[:] = 3.0, []
    samples, rate, details = audio._song_as_long_as_asked({"duration_s": 10, "seed": 5})
    assert len(seeds) == audio.SONG_TRIES and details["seed"] == 5, "nothing longer came: the first is kept"
