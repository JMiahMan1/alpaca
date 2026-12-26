"""Whole songs with ACE-Step 1.5, every step on every card at once.

A thin service around ``ace-server`` (acestep.cpp, with patches/acestep-every-card.patch). Each song
starts it twice: the language model that composes, then the model that makes the sound. Both spread
their layers over all the cards. The process ends with each step: an idle CUDA process keeps memory
that the household's language model needs.

    POST /song    {caption, lyrics, duration, ...}  ->  audio/wav, details in the X-Song header
                  with ``task_type`` and ``source_b64`` (WAV or MP3) a song that exists is changed, see ``CHANGES``
    GET  /health  ->  {status, busy, step, cards}

``lyrics``: "[Instrumental]" (default) has no voice, "" lets the engine write them.
Only the standard library, so the image needs nothing but the engine.
"""

from __future__ import annotations

import base64
import ctypes
import json
import logging
import os
import subprocess
import threading
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("music_server")

MODELS_DIR = os.getenv("MUSIC_MODELS_DIR", "/models")
ENGINE = os.getenv("MUSIC_ENGINE_BIN", "ace-server")
PORT = int(os.getenv("MUSIC_PORT", "8086"))
STEP_TIMEOUT_S = float(os.getenv("MUSIC_STEP_TIMEOUT_S", "900"))
MIN_SECONDS, MAX_SECONDS = 10.0, 600.0

#: What a caller may set: name -> type. Everything else keeps the engine's own default.
FIELDS: dict[str, type] = {
    "caption": str, "lyrics": str, "bpm": int, "duration": float, "keyscale": str, "timesignature": str,
    "vocal_language": str, "seed": int, "lm_temperature": float, "lm_cfg_scale": float, "lm_negative_prompt": str,
    "inference_steps": int, "guidance_scale": float, "shift": float, "synth_model": str, "lm_model": str,
    "task_type": str, "track": str, "repainting_start": float, "repainting_end": float,
    "audio_cover_strength": float, "cover_noise_strength": float,
}

NEW_SONG = "text2music"
#: What can be done with a song that exists -> the kind of sound model that can do it. The composer has no part in it.
CHANGES = {
    "cover": "turbo", "cover-nofsq": "turbo", "repaint": "turbo", "lego": "base", "extract": "base", "complete": "base",
}
#: The full model needs many small steps, the turbo one brings its own few.
BASE_SETTINGS = {"inference_steps": 50, "guidance_scale": 1.0, "shift": 1.0}
TRACKS = ("vocals", "backing_vocals", "drums", "bass", "guitar", "keyboard", "percussion", "strings", "synth", "fx",
          "brass", "woodwinds")
MAX_SOURCE_BYTES = 200 * 1024 * 1024

_turn = threading.Lock()
_state: dict[str, Any] = {"step": "idle", "engine": None, "stop": False}


class EngineError(RuntimeError):
    """The engine could not make this song; the message says why."""


def find_cards() -> list[dict[str, Any]]:
    """Every CUDA card, most memory first. Asks the driver only, so it takes no memory itself."""
    try:
        cuda = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return []
    count = ctypes.c_int()
    if cuda.cuInit(0) or cuda.cuDeviceGetCount(ctypes.byref(count)):
        return []
    cards = []
    for index in range(count.value):
        device, name, total = ctypes.c_int(), ctypes.create_string_buffer(100), ctypes.c_size_t()
        cuda.cuDeviceGet(ctypes.byref(device), index)
        cuda.cuDeviceGetName(name, 100, device)
        cuda.cuDeviceTotalMem_v2(ctypes.byref(total), device)
        cards.append({"index": index, "name": name.value.decode(errors="replace"), "memory_mb": total.value >> 20})
    return sorted(cards, key=lambda card: -card["memory_mb"])


def sound_model(kind: str) -> str | None:
    """The file of the ``turbo`` or the ``base`` sound model; the engine itself would take the first one it finds."""
    return next((path.name for path in sorted(Path(MODELS_DIR).glob("acestep-v15-*.gguf")) if f"-{kind}-" in path.name), None)


def read_source(data: dict[str, Any], song: dict[str, Any]) -> bytes | None:
    """The song that is to be changed, or None for a new one."""
    task = song.get("task_type", NEW_SONG)
    if task == NEW_SONG:
        return None
    if task not in CHANGES:
        raise ValueError(f"task_type must be one of {', '.join([NEW_SONG, *CHANGES])}")
    if CHANGES[task] == "base":
        if not set(song.get("track", "").lower().replace(" ", "").split("|")) <= set(TRACKS):
            raise ValueError(f"track must be one of {', '.join(TRACKS)}")
        song["track"] = song["track"].lower()
    try:
        source = base64.b64decode(str(data.get("source_b64") or ""), validate=True)
    except ValueError:
        raise ValueError("source_b64 is not base64") from None
    if not source:
        raise ValueError(f"{task} changes a song that exists: source_b64 is required")
    if len(source) > MAX_SOURCE_BYTES:
        raise ValueError(f"the song may have at most {MAX_SOURCE_BYTES >> 20} MB")
    return source


def with_file(song: dict[str, Any], source: bytes) -> tuple[bytes, str]:
    """The request and the song as one form.

    For a new style or section the song is also what the new sound is to resemble. A new
    instrument or band is not to sound like the song it joins.
    """
    edge = uuid.uuid4().hex
    body = b""
    files = ("audio", "ref_audio") if CHANGES.get(song.get("task_type", "")) == "turbo" else ("audio",)
    for name, kind, content in (("request", "application/json", json.dumps(song).encode()),
                                *((name, "application/octet-stream", source) for name in files)):
        body += (f'--{edge}\r\nContent-Disposition: form-data; name="{name}"; filename="{name}"\r\n'
                 f"Content-Type: {kind}\r\n\r\n").encode() + content + b"\r\n"
    return body + f"--{edge}--\r\n".encode(), f"multipart/form-data; boundary={edge}"


def read_request(data: Any) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError("the request must be a JSON object")
    song: dict[str, Any] = {}
    for name, kind in FIELDS.items():
        if data.get(name) is None:
            continue
        try:
            song[name] = kind(data[name])
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be a {kind.__name__}") from None
    kind = CHANGES.get(song.get("task_type", NEW_SONG), "turbo")
    if kind == "turbo" and not song.get("caption", "").strip():
        raise ValueError("caption is required")
    song.setdefault("lyrics", "[Instrumental]")
    if "synth_model" not in song and (model := sound_model(kind)):
        song["synth_model"] = model
    if kind == "base":
        if "synth_model" not in song:
            raise ValueError("this needs the full sound model (acestep-v15-*-base-*.gguf), which is not here")
        for name, value in BASE_SETTINGS.items():
            song.setdefault(name, value)
    if "duration" in song and not MIN_SECONDS <= song["duration"] <= MAX_SECONDS:
        raise ValueError(f"duration must be within {MIN_SECONDS:g}..{MAX_SECONDS:g} seconds")
    song["output_format"] = "wav16"
    return song


def first_audio(body: bytes, content_type: str) -> bytes:
    """The WAV out of the engine's multipart answer (audio and latents, in pairs)."""
    if body.startswith(b"RIFF"):
        return body
    if "boundary=" not in content_type:
        raise EngineError("the engine sent no sound")
    boundary = b"--" + content_type.split("boundary=", 1)[1].split(";")[0].strip().strip('"').encode()
    for part in body.split(boundary):
        _head, separator, content = part.partition(b"\r\n\r\n")
        if separator and content.startswith(b"RIFF"):
            return content.removesuffix(b"\r\n")
    raise EngineError("the engine sent no sound")


class Engine:
    """One ace-server process on every card at once, for one step."""

    def __init__(self, port: int):
        self.base = f"http://127.0.0.1:{port}"
        # The engine spreads each model over all the cards it sees, so none may be hidden from it.
        env = {name: value for name, value in os.environ.items() if name != "CUDA_VISIBLE_DEVICES"}
        if _state["stop"]:
            raise EngineError("somebody else needs the cards")
        self.process = subprocess.Popen([ENGINE, "--models", MODELS_DIR, "--port", str(port)], env=env)
        _state["engine"] = self.process

    def __enter__(self) -> Engine:
        try:
            for _ in range(300):
                if self.process.poll() is not None:
                    raise EngineError(f"the engine stopped with code {self.process.returncode}")
                try:
                    self._ask("/health")
                    return self
                except (OSError, ValueError):
                    time.sleep(0.1)
            raise EngineError("the engine did not start")
        except BaseException:
            self.__exit__()
            raise

    def __exit__(self, *_exc: object) -> None:
        self.process.terminate()
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()

    def _ask(self, path: str, data: Any = None) -> tuple[bytes, str]:
        """``data`` is JSON, or a body that is ready with its type."""
        body, kind = data if isinstance(data, tuple) else (json.dumps(data).encode(), "application/json")
        request = urllib.request.Request(self.base + path, None if data is None else body, {"Content-Type": kind})
        with urllib.request.urlopen(request, timeout=120) as answer:
            return answer.read(), answer.headers.get("Content-Type", "")

    def run(self, step: str, data: Any) -> tuple[bytes, str]:
        """Hand in one step, wait for it, return its result."""
        try:
            number = json.loads(self._ask(f"/{step}", data)[0])["id"]
            until = time.monotonic() + STEP_TIMEOUT_S
            while time.monotonic() < until:
                if self.process.poll() is not None:
                    raise EngineError(f"the engine stopped during {step} with code {self.process.returncode}")
                state = json.loads(self._ask(f"/job?id={number}")[0])
                if state.get("status") == "done":
                    return self._ask(f"/job?id={number}&result=1")
                if state.get("status") not in ("queued", "pending", "running"):
                    raise EngineError(f"{step} {state.get('status')}: {state.get('error') or 'no reason given'}")
                time.sleep(0.25)
        except urllib.error.HTTPError as error:
            raise EngineError(f"{step}: {error.read().decode(errors='replace')[:300]}") from error
        except OSError as error:
            raise EngineError(f"{step}: {error}") from error
        raise EngineError(f"{step} took longer than {STEP_TIMEOUT_S:g} s")


def make_song(song: dict[str, Any], source: bytes | None = None) -> tuple[bytes, dict[str, Any]]:
    started = time.monotonic()
    score = song
    if source is None:
        _state["step"] = "composing"
        with Engine(PORT + 1) as engine:
            written = json.loads(engine.run("lm", song)[0])
        score = written[0] if isinstance(written, list) else written
    composed = time.monotonic()
    _state["step"] = "making the sound"
    with Engine(PORT + 2) as engine:
        wav = first_audio(*engine.run("synth", score if source is None else with_file(song, source)))
    done = time.monotonic()
    details = {name: score.get(name) for name in ("caption", "lyrics", "bpm", "duration", "keyscale", "timesignature",
                                                  "vocal_language", "seed", "lm_model", "synth_model", "task_type", "track")}
    details.update(engine="ace-step-1.5", compose_s=round(composed - started, 1), sound_s=round(done - composed, 1),
                   cards=[card["name"] for card in find_cards()])
    logger.info("song of %s s (%s): composed in %s s, sound in %s s, on %s", details["duration"], song.get("task_type", NEW_SONG),
                details["compose_s"], details["sound_s"], " and ".join(dict.fromkeys(details["cards"])) or "the processor")
    return wav, details


class Handler(BaseHTTPRequestHandler):
    def _answer(self, status: int, body: bytes, kind: str = "application/json", **headers: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        for name, value in headers.items():
            self.send_header(name.replace("_", "-"), value)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path != "/health":
            return self._answer(404, b'{"error": "not found"}')
        body = {"status": "ok", "busy": _turn.locked(), "step": _state["step"], "cards": find_cards()}
        return self._answer(200, json.dumps(body).encode())

    def do_POST(self) -> None:
        if self.path != "/song":
            return self._answer(404, b'{"error": "not found"}')
        try:
            data = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            song = read_request(data)
            source = read_source(data, song)
        except ValueError as error:
            return self._answer(400, json.dumps({"error": str(error)}).encode())
        try:
            with _turn:
                try:
                    wav, details = make_song(song, source)
                finally:
                    _state.update(step="idle", engine=None)
        except Exception as error:
            logger.exception("a song failed")
            return self._answer(500, json.dumps({"error": str(error)}).encode())
        return self._answer(200, wav, "audio/wav", X_Song=base64.b64encode(json.dumps(details).encode()).decode())

    def do_DELETE(self) -> None:
        """Stop the song that is being made and answer once the cards are free."""
        if self.path != "/song":
            return self._answer(404, b'{"error": "not found"}')
        _state["stop"] = True
        try:
            if (engine := _state["engine"]) is not None:
                engine.kill()
            with _turn:
                pass
        finally:
            _state["stop"] = False
        return self._answer(200, b'{"status": "stopped"}')

    def log_message(self, format: str, *args: Any) -> None:
        if "/health" not in str(args[:1]):
            logger.info(format, *args)


if __name__ == "__main__":
    logger.info("music server on port %s, cards: %s", PORT, find_cards())
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
