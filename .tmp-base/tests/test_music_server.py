"""The song service, against a stand-in for ace-server that speaks its protocol."""
import json
import socket
import sys
import textwrap
import threading
import time
import urllib.error
import urllib.request
from base64 import b64decode, b64encode
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import music_server

pytestmark = pytest.mark.own_service

BIG, SMALL = {"index": 1, "name": "Big", "memory_mb": 16000}, {"index": 0, "name": "Small", "memory_mb": 8000}

FAKE_ENGINE = '''\
#!{python}
import json, os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
port, results, looks = int(sys.argv[sys.argv.index("--port") + 1]), {{}}, []
class H(BaseHTTPRequestHandler):
    def say(self, body, kind="application/json"):
        self.send_response(200); self.send_header("Content-Type", kind); self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        if self.path == "/health": return self.say(b'{{"status":"ok"}}')
        if self.path.endswith("&result=1"): return self.say(*results["1"])
        looks.append(1)
        self.say(json.dumps({{"status": os.environ.get("FAKE_END", "done") if len(looks) > 1 else "running"}}).encode())
    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        if self.headers["Content-Type"].startswith("multipart/"):
            song = json.loads(body.split(b"\\r\\n\\r\\n", 1)[1].split(b"\\r\\n--", 1)[0])
            alike = song["task_type"] not in ("lego", "extract", "complete")
            assert body.count(b"the old song") == 1 + alike and b'name="audio"' in body and (b'name="ref_audio"' in body) == alike
            song["audio_codes"] = "1,2,3"
        else:
            song = json.loads(body)
        with open(os.environ["FAKE_LOG"], "a") as log:
            log.write(self.path + (" " + song["task_type"] if "task_type" in song else "") + " on " + os.environ.get("CUDA_VISIBLE_DEVICES", "none") + "\\n")
        if self.path == "/lm":
            song.update(bpm=120, keyscale="C major", audio_codes="1,2,3"); song.setdefault("duration", 60)
            results["1"] = (json.dumps([song]).encode(), "application/json")
        else:
            assert song["audio_codes"] == "1,2,3"
            wav = b"RIFF\\r\\n\\r\\nsound\\r\\n--b"
            results["1"] = (b"--xx\\r\\nContent-Type: audio/wav\\r\\n\\r\\n" + wav + b"\\r\\n--xx\\r\\n"
                            b"Content-Type: application/octet-stream\\r\\n\\r\\nlatent\\r\\n--xx--\\r\\n", "multipart/mixed; boundary=xx")
        self.say(b'{{"id":"1"}}')
    def log_message(self, *a): pass
HTTPServer(("127.0.0.1", port), H).serve_forever()
'''


def _server_with_a_free_neighbour() -> ThreadingHTTPServer:
    """The engine listens on the port after the server's; another test may hold that one."""
    for _ in range(50):
        server = ThreadingHTTPServer(("127.0.0.1", 0), music_server.Handler)
        try:
            with socket.create_server(("127.0.0.1", server.server_address[1] + 1)):
                return server
        except (OSError, OverflowError):
            server.server_close()
    raise RuntimeError("no two free ports side by side")


@pytest.fixture
def service(tmp_path, monkeypatch):
    engine = tmp_path / "ace-server"
    engine.write_text(textwrap.dedent(FAKE_ENGINE.format(python=sys.executable)), encoding="utf-8")
    engine.chmod(0o755)
    monkeypatch.setenv("FAKE_LOG", str(tmp_path / "log"))
    monkeypatch.setattr(music_server, "ENGINE", str(engine))
    monkeypatch.setattr(music_server, "find_cards", lambda: [BIG, SMALL])
    server = _server_with_a_free_neighbour()
    monkeypatch.setattr(music_server, "PORT", server.server_address[1])
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def ask(song):
        request = urllib.request.Request(f"http://127.0.0.1:{server.server_address[1]}/song", json.dumps(song).encode())
        try:
            with urllib.request.urlopen(request, timeout=30) as answer:
                return answer.status, answer.read(), json.loads(b64decode(answer.headers["X-Song"]))
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read()), None

    ask.log = lambda: (tmp_path / "log").read_text().splitlines()
    yield ask
    server.shutdown()


def test_a_song_uses_both_cards_and_leaves_nothing_running(service, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")  # even then no card is hidden from the engine
    started = []
    real = music_server.subprocess.Popen
    monkeypatch.setattr(music_server.subprocess, "Popen", lambda *a, **k: started.append(real(*a, **k)) or started[-1])
    status, wav, details = service({"caption": "calm piano", "duration": 60})
    assert (status, wav) == (200, b"RIFF\r\n\r\nsound\r\n--b"), "the sound may contain line ends and dashes"
    assert service.log() == ["/lm on none", "/synth on none"], "no card is hidden from the engine"
    assert details["cards"] == ["Big", "Small"] and details["bpm"] == 120
    assert details["lyrics"] == "[Instrumental]"
    assert [process.poll() is not None for process in started] == [True, True]


def test_the_engine_failing_is_said(service, monkeypatch):
    monkeypatch.setenv("FAKE_END", "failed")
    status, answer, _details = service({"caption": "calm piano"})
    assert status == 500 and "lm failed" in answer["error"]


def test_a_song_is_stopped_when_somebody_speaks_and_the_next_one_works(service, monkeypatch):
    monkeypatch.setenv("FAKE_END", "running")  # never done by itself
    got = []
    asking = threading.Thread(target=lambda: got.append(service({"caption": "calm piano"})))
    asking.start()
    until = time.monotonic() + 10
    while music_server._state["engine"] is None and time.monotonic() < until:
        time.sleep(0.02)
    request = urllib.request.Request(f"http://127.0.0.1:{music_server.PORT}/song", method="DELETE")
    with urllib.request.urlopen(request, timeout=10) as answer:
        assert answer.status == 200
    asking.join(10)
    assert got[0][0] == 500 and music_server._state == {"step": "idle", "engine": None, "stop": False}
    monkeypatch.setenv("FAKE_END", "done")
    assert service({"caption": "calm piano"})[0] == 200


@pytest.mark.parametrize("song", [{}, {"caption": " "}, {"caption": "x", "duration": 5}, {"caption": "x", "bpm": "fast"}, []])
def test_a_wrong_request_is_refused_before_anything_starts(song):
    with pytest.raises(ValueError):
        music_server.read_request(song)


def test_empty_lyrics_mean_the_engine_writes_them():
    assert music_server.read_request({"caption": "x", "lyrics": ""})["lyrics"] == ""


OLD = b64encode(b"the old song").decode()


@pytest.fixture
def models(tmp_path, monkeypatch):
    for name in ("acestep-5Hz-lm-4B-Q8_0", "acestep-v15-xl-base-Q6_K", "acestep-v15-xl-turbo-Q6_K"):
        (tmp_path / f"{name}.gguf").touch()
    monkeypatch.setattr(music_server, "MODELS_DIR", str(tmp_path))
    return tmp_path


def test_a_song_that_exists_is_changed_without_composing_a_new_one(service, models):
    status, wav, details = service({"caption": "folk", "task_type": "repaint", "repainting_start": 10, "repainting_end": 20,
                                    "source_b64": OLD})
    assert status == 200 and wav.startswith(b"RIFF") and details["task_type"] == "repaint"
    assert service.log() == ["/synth repaint on none"]


def test_each_task_gets_the_model_that_can_do_it(models):
    assert music_server.read_request({"caption": "x"})["synth_model"] == "acestep-v15-xl-turbo-Q6_K.gguf"
    one = music_server.read_request({"task_type": "extract", "track": "vocals"})
    assert (one["synth_model"], one["inference_steps"]) == ("acestep-v15-xl-base-Q6_K.gguf", 50)
    (models / "acestep-v15-xl-base-Q6_K.gguf").unlink()
    with pytest.raises(ValueError, match="full sound model"):
        music_server.read_request({"task_type": "extract", "track": "vocals"})


@pytest.mark.parametrize("song,why", [
    ({"caption": "x", "task_type": "sing"}, "task_type must"), ({"caption": "x", "task_type": "cover"}, "source_b64 is required"),
    ({"caption": "x", "task_type": "cover", "source_b64": "!"}, "not base64"),
    ({"task_type": "extract", "track": "spoons", "source_b64": OLD}, "track must"),
])
def test_a_wrong_change_is_refused(models, song, why):
    with pytest.raises(ValueError, match=why):
        music_server.read_source(song, music_server.read_request(song))
