#!/usr/bin/env python3
"""
audio_server.py

Alpaca audio generation server: voice (TTS) + music generation behind one
FastAPI service, sized for an RTX 4060 (8 GB shared with llama-server).

Voice   : Kokoro-82M  (hexgrad/Kokoro-82M, Apache-2.0) - 24 kHz narration.
          + optional OpenVoice V2 tone color (myshell-ai/OpenVoiceV2, MIT) for custom voices.
Music   : MusicGen    (facebook/musicgen-small, weights CC-BY-NC) - 32 kHz clips.

VRAM discipline (the card is shared with llama-server):
- Models load lazily on first use and are unloaded when the OTHER model is
  requested or after AUDIO_IDLE_UNLOAD_S seconds of inactivity.
- torch.cuda.empty_cache() after every generation so freed blocks return to
  the driver instead of being hoarded by the allocator.

Endpoints:
  GET  /health        -> status, loaded models, VRAM usage, voice list
  POST /api/tts       -> {text, voice?, speed?, sentence_pause_s?, paragraph_pause_s?, normalize?} -> wav b64
                         voice may blend several, e.g. "am_michael,am_fenrir"
                         voice "piper:<name>" speaks with Piper from PIPER_VOICES_DIR
                           (CPU, the voice's own sample rate; no blends, no clone)
                         normalize (default true) runs tts_text + audio/tts_lexicon.json
                         clone=<voice id>, clone_tau?, clone_seed? re-timbres Kokoro into a custom voice
                           clone_seed pins the converter's latent draw so every sentence
                           of one narration is the same voice; null opts out
  POST /api/tts/normalize -> {text} -> {text, sentences}  preview of what will be spoken
  GET  /api/voices/prompts -> read-aloud script for recording a custom voice
  GET  /api/voices    -> custom voice profiles
  POST /api/voices    -> {name, consent, recordings: [{prompt_id, audio_b64}]} -> profile
  POST /api/voices/learn -> {consent, clips} -> build/refresh a profile from learned clips
  PATCH  /api/voices/<id> -> {name?, base_voice?} edit a profile
  DELETE /api/voices/<id>
  POST /api/voices/identify   -> {audio_b64, threshold?} -> who is speaking
  POST /api/voices/calibrate  -> {clips: [{voice_id, audio_b64}]} -> own vs impostor scores
  POST /api/music     -> {prompt, duration_s?, temperature?, guidance_scale?, seed?, top_k?, loop?} -> wav b64
                         loop=true returns a seamless loop cut to whole bars (meta.bpm, meta.bars, meta.loop_s)
                         (one clip <= AUDIO_MAX_MUSIC_S, queued with songs, answered when done)
  POST /api/music/jobs -> {prompt, duration_s<=AUDIO_MAX_SONG_S, structure?} -> 202 {id, status, position}
  GET  /api/music/jobs/<id> -> status, position, progress {done,total,section}; audio_b64 when done
  DELETE /api/music/jobs/<id> -> cancel a queued job
  POST /talk          -> a conversation in lifelike voices, see talk_voices.py (ask the proxy: /v1/audio/talk)
  POST /api/unload    -> free all VRAM immediately
"""

import asyncio
import base64
import hashlib
import io
import json
import logging
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response

import tts_helper
import tts_text
import voice_clone

logger = logging.getLogger("audio_server")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

IDLE_UNLOAD_S = int(os.getenv("AUDIO_IDLE_UNLOAD_S", "180"))
#: How long Kokoro may sit idle before it is unloaded; 0 keeps it loaded. Jarvis speaks every
#: voice reply here, and a cold load costs ~15 s, so its host sets 0. Kokoro holds well under
#: 1 GB. The OpenVoice cloner still leaves after IDLE_UNLOAD_S.
TTS_IDLE_UNLOAD_S = int(os.getenv("AUDIO_TTS_IDLE_UNLOAD_S", str(IDLE_UNLOAD_S)))
DEVICE = os.getenv("AUDIO_DEVICE", "cuda")
TTS_MODEL_ID = os.getenv("TTS_MODEL_ID", "hexgrad/Kokoro-82M")
MUSIC_MODEL_ID = os.getenv("MUSIC_MODEL_ID", "facebook/musicgen-small")
#: Where whole songs are made with ACE-Step (through the proxy, which clears the cards for it).
#: Empty: MusicGen makes everything, as it does when that server is not there.
SONG_ENGINE_URL = os.getenv("SONG_ENGINE_URL", "")
#: The shortest piece that engine writes; a shorter request gets the start of one.
SONG_ENGINE_MIN_S = 10.0
SONG_ENGINE_AGAIN_S = 20.0
#: Speaks conversations in a process of its own; unfinished ones go on for a day, then their folder goes.
TALK_PROGRAM = str(Path(__file__).with_name("talk_voices.py"))
TALK_FOLDER = Path(tempfile.gettempdir()) / "talk"
TALK_KEPT_S = 86400.0
#: What the single lines are kept at (the voices speak at it), and how loud a finished podcast is.
TALK_KEPT_RATE, TALK_LUFS = 24000, -16.0
MAX_MUSIC_SECONDS = float(os.getenv("AUDIO_MAX_MUSIC_S", "30"))
MAX_TTS_CHARS = int(os.getenv("AUDIO_MAX_TTS_CHARS", "4000"))

KOKORO_VOICES = [
    "af_heart",
    "af_alloy",
    "af_aoede",
    "af_bella",
    "af_jessica",
    "af_kore",
    "af_nicole",
    "af_nova",
    "af_river",
    "af_sarah",
    "af_sky",
    "am_adam",
    "am_echo",
    "am_eric",
    "am_fenrir",
    "am_liam",
    "am_michael",
    "am_onyx",
    "am_puck",
    "am_santa",
    "bf_alice",
    "bf_emma",
    "bf_isabella",
    "bf_lily",
    "bm_daniel",
    "bm_fable",
    "bm_george",
    "bm_lewis",
]

#: Used when nothing else decides the base voice: no clone, or a clone whose
#: pitch could not be measured. Kept as an explicit constant so the fallback is
#: visible in the response meta rather than arriving as a surprise.
DEFAULT_BASE_VOICE = "af_heart"

# --------------------------------------------------------------------------- #
# Piper voices                                                                 #
# --------------------------------------------------------------------------- #
#
# `voice: "piper:<name>"` speaks with Piper (piper-tts, onnxruntime on the CPU)
# from `<name>.onnx` + `<name>.onnx.json` in PIPER_VOICES_DIR, so Jarvis can send
# every voice it uses here, not only Kokoro ones. Piper needs no GPU and never
# touches the Kokoro pipeline or its lock. The WAV is at the voice's own rate
# (22050 Hz for "medium" voices); nothing resamples it.

PIPER_PREFIX = "piper:"
PIPER_VOICES_DIR = os.getenv("PIPER_VOICES_DIR", os.path.join(voice_clone.VOICES_DIR, "piper"))
_piper_voices: dict[str, object] = {}  # name -> loaded PiperVoice, loaded once
_piper_lock = asyncio.Lock()


class PiperUnavailable(RuntimeError):
    """Piper cannot run here: the package or the voices directory is missing."""


def _piper_names() -> list[str]:
    """Model names in PIPER_VOICES_DIR with both the .onnx and its .onnx.json."""
    try:
        files = set(os.listdir(PIPER_VOICES_DIR))
    except OSError:
        return []
    return sorted(f[: -len(".onnx")] for f in files if f.endswith(".onnx") and f + ".json" in files)


def _piper_status() -> dict:
    try:
        import piper  # noqa: F401

        package_error = None
    except Exception as exc:
        package_error = f"piper-tts is not installed: {exc}"
    dir_ok = os.path.isdir(PIPER_VOICES_DIR)
    return {
        "engine": "piper",
        "available": package_error is None and dir_ok,
        "voices_dir": PIPER_VOICES_DIR,
        "voices": [PIPER_PREFIX + n for n in _piper_names()],
        "loaded": sorted(PIPER_PREFIX + n for n in _piper_voices),
        "error": package_error or (None if dir_ok else f"Piper voices directory {PIPER_VOICES_DIR} does not exist"),
    }


def _load_piper(name: str):
    """The cached PiperVoice for `name`; raises PiperUnavailable / KeyError."""
    cached = _piper_voices.get(name)
    if cached is not None:
        return cached
    try:
        from piper import PiperVoice
    except Exception as exc:
        raise PiperUnavailable(f"piper-tts is not installed: {exc}") from exc
    if not os.path.isdir(PIPER_VOICES_DIR):
        raise PiperUnavailable(f"Piper voices directory {PIPER_VOICES_DIR} does not exist")
    if name not in _piper_names():
        raise KeyError(name)
    model = os.path.join(PIPER_VOICES_DIR, name + ".onnx")
    voice = PiperVoice.load(model, config_path=model + ".json")
    _piper_voices[name] = voice
    logger.info(f"[audio] Piper voice loaded: {name}")
    return voice


def _piper_synth(voice, text: str, speed: float):
    """Synthesize one piece of text; returns (float32 samples, sample_rate).

    piper-tts 1.3+ has `synthesize_wav(text, wav_file, syn_config)`; older
    releases wrote the WAV from `synthesize(text, wav_file, length_scale=...)`.
    Either way the WAV header carries the voice's native rate.
    """
    import numpy as np

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        if hasattr(voice, "synthesize_wav"):
            syn_config = None
            if speed != 1.0:
                from piper import SynthesisConfig

                syn_config = SynthesisConfig(length_scale=1.0 / speed)
            voice.synthesize_wav(text, wf, syn_config=syn_config)
        else:
            kwargs = {} if speed == 1.0 else {"length_scale": 1.0 / speed}
            voice.synthesize(text, wf, **kwargs)
    buf.seek(0)
    with wave.open(buf, "rb") as wf:
        sr = wf.getframerate()
        frames = wf.readframes(wf.getnframes())
    return np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0, sr


# Kokoro's misaki pronunciation links, "[word](/ipa/)": Piper would read the
# brackets and IPA aloud, so it gets the plain word.
_MISAKI_LINK = re.compile(r"\[([^\[\]]+)\]\(/[^)]*/\)")


def _piper_text(text: str) -> str:
    return _MISAKI_LINK.sub(r"\1", text)


MUSIC_PRESETS = [
    "lo-fi hip hop beat with warm vinyl crackle, mellow keys, relaxed drums",
    "upbeat synthwave chase theme, driving arpeggios, retro 80s lead",
    "epic orchestral boss battle, pounding timpani, brass fanfare",
    "gentle acoustic folk loop, fingerpicked guitar, soft shaker",
    "dark ambient dungeon crawler drone, distant echoes, low pulses",
    "chiptune arcade boss fight, square leads, fast snare rolls",
]

_state: dict[str, object] = {
    "tts": None,  # KPipeline instance once loaded
    "tts_helpers": {},  # the same on the other cards, by card number
    "music": None,  # {"model": ..., "processor": ...} once loaded
    "loading": set(),  # model names currently loading
    "last_used": {"tts": 0.0, "music": 0.0, "music_cpu": 0.0},
    "music_cpu": None,  # CPU MusicGen, used when the GPU has no room
    "music_busy": False,  # a music job is running (the GPU model must stay)
}
_lock = asyncio.Lock()
_pairing_tasks: set = set()  # keeps running background searches from being garbage collected

app_start = time.time()
app = FastAPI(title="alpaca-audio-server")


def _torch():
    import torch

    return torch


def _device() -> str:
    t = _torch()
    if DEVICE == "cuda" and not t.cuda.is_available():
        logger.warning("CUDA requested but unavailable; falling back to CPU")
        return "cpu"
    return DEVICE


def _wav_bytes(samples_f32, sample_rate: int, peak_normalize: bool = True) -> bytes:
    """Encode float32 samples (-1..1; mono, or one column per channel) as a 16-bit PCM WAV.

    Peak normalising scales every request by its own loudest sample, so two
    narrations of the same voice come out at different levels. A caller joining
    many requests into one programme passes `peak_normalize=False` and levels
    them itself; the samples are then only clipped to range.
    """
    import numpy as np

    arr = np.asarray(samples_f32, dtype=np.float32)
    peak = float(np.max(np.abs(arr))) if arr.size else 1.0
    arr = arr / max(peak, 1e-6) if peak_normalize and peak > 0 else np.clip(arr, -1.0, 1.0)
    pcm16 = (arr * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1 if arr.ndim == 1 else arr.shape[1])
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _free_vram_mb() -> tuple[int | None, int | None]:
    try:
        t = _torch()
        if not t.cuda.is_available():
            return None, None
        free_b, total_b = t.cuda.mem_get_info()
        return int(free_b // (1024 * 1024)), int(total_b // (1024 * 1024))
    except Exception as e:  # pragma: no cover - diagnostics only
        logger.debug(f"mem_get_info failed: {e}")
        return None, None


def _empty_cache() -> None:
    try:
        t = _torch()
        if t.cuda.is_available():
            t.cuda.empty_cache()
    except Exception as e:  # pragma: no cover
        logger.debug(f"empty_cache failed: {e}")


#: What Kokoro needs free on the card before it moves back there: its weights plus one long sentence.
TTS_ROOM_MB = 1500


def _card_is_full(error: BaseException) -> bool:
    return "out of memory" in str(error).lower()


def _sound(pipe, text: str, **options) -> list:
    import numpy as np

    return [np.asarray(r.audio, dtype=np.float32) for r in pipe(text, **options) if getattr(r, "audio", None) is not None]


def _speak(pipe, text: str, **options) -> list:
    """The sound of `text`, one array per piece. A full card makes speech slower, never silent.

    The language model shares the card and is loaded again while people talk. Without room there the voice
    assistant said nothing at all; on the processor a sentence takes about as long as saying it.
    """

    def run() -> list:
        return _sound(pipe, text, **options)

    model = getattr(pipe, "model", None)
    if getattr(getattr(model, "device", None), "type", None) == "cpu" and _device() == "cuda":
        free, _ = _free_vram_mb()
        if free is not None and free >= TTS_ROOM_MB:
            model.to("cuda")
            logger.info("[audio] room on the card again, speech is back there")
    try:
        return run()
    except RuntimeError as error:
        if not _card_is_full(error):
            raise
    _empty_cache()
    try:
        return run()
    except RuntimeError as error:
        if model is None or not _card_is_full(error):
            raise
    logger.warning("[audio] no room on the card, this speech runs on the processor")
    model.to("cpu")
    _empty_cache()
    return run()


def _speakers(pipe, sentences: int) -> list:
    """The voices that share a text: the loaded one, and a helper on every other card with room for it."""
    helpers: dict = _state["tts_helpers"]  # type: ignore[assignment]
    for card in [card for card, helper in helpers.items() if not helper.alive()]:
        del helpers[card]
    on = getattr(getattr(getattr(pipe, "model", None), "device", None), "type", None)
    if sentences < 2 or on != "cuda" or _device() != "cuda":
        return [pipe]
    own = getattr(pipe.model.device, "index", None) or 0
    for card in range(_torch().cuda.device_count()):
        try:
            if card == own or card in helpers or tts_helper.free_mb(card) < TTS_ROOM_MB:
                continue
            helpers[card] = tts_helper.Helper(card, TTS_MODEL_ID)
            logger.info(f"[audio] card {card} helps with long texts")
        except OSError as error:
            logger.warning(f"[audio] card {card} cannot help: {error}")
    return [pipe, *helpers.values()][:sentences]


def _speak_all(pipe, sentences: list[str], **options) -> list[list]:
    """The sound of every sentence, in order. Every card takes the next one as soon as it is free."""
    speakers = _speakers(pipe, len(sentences))
    spoken: list = [None] * len(sentences)
    waiting = iter(range(len(sentences)))
    counter = threading.Lock()
    left = len(sentences)

    def take() -> int | None:
        nonlocal left
        with counter:
            left -= 1
            return next(waiting, None)

    def work(speaker) -> None:
        if speaker is not pipe and not speaker.wait_ready(lambda: left > 0):
            return
        while (number := take()) is not None:
            if speaker is pipe:
                spoken[number] = _speak(pipe, sentences[number], **options)
                continue
            try:
                spoken[number] = speaker.say(sentences[number], options)
            except tts_helper.HelperGone as error:
                # Something larger moved in there. The first voice says what is still missing.
                logger.info(f"[audio] card {speaker.card} no longer helps: {error}")
                speaker.stop()
                return

    if len(speakers) == 1:
        work(pipe)
    else:
        with ThreadPoolExecutor(len(speakers)) as pool:
            for done in [pool.submit(work, speaker) for speaker in speakers]:
                done.result()
    return [_speak(pipe, text, **options) if sound is None else sound for text, sound in zip(sentences, spoken, strict=True)]


async def _unload_model(name: str) -> bool:
    """Drop a loaded model and release its CUDA memory. Returns True if it was loaded."""
    async with _lock:
        if name == "tts" and (_state["tts"] is not None or voice_clone.loaded()):
            # The OpenVoice converter only runs alongside Kokoro, so it shares its lifetime.
            _state["tts"] = None
            for helper in _state["tts_helpers"].values():  # type: ignore[attr-defined]
                helper.stop()
            _state["tts_helpers"].clear()  # type: ignore[attr-defined]
            voice_clone.unload()
        elif name == "music" and _state["music"] is not None:
            if _state.get("music_busy"):
                return False  # a song is being written on it; TTS shares the card
            _state["music"] = None
        else:
            return False
        await asyncio.to_thread(_empty_cache)
        logger.info(f"[audio] unloaded {name}, VRAM returned to driver")
        return True


async def _ensure_model(name: str):
    """Load tts/music into memory, evicting the other model first."""
    if name == "tts":
        if _state["tts"] is not None:
            last_used: dict[str, float] = _state["last_used"]  # type: ignore[assignment]
            last_used["tts"] = time.time()
            return _state["tts"]
    else:
        if _state["music"] is not None:
            last_used2: dict[str, float] = _state["last_used"]  # type: ignore[assignment]
            last_used2["music"] = time.time()
            return _state["music"]

    other = "music" if name == "tts" else "tts"
    evicted = await _unload_model(other)

    loading: set[str] = _state["loading"]  # type: ignore[assignment]
    if name in loading:
        raise RuntimeError(f"{name} model is already loading")
    loading.add(name)
    logger.info(f"[audio] loading {name} ({'evicted ' + other + ' first, ' if evicted else ''}device={_device()}) ...")
    try:
        if name == "tts":

            def _load_tts():
                from kokoro import KPipeline

                try:
                    return KPipeline(lang_code="a", repo_id=TTS_MODEL_ID)  # 'a' = American English
                except RuntimeError as error:
                    if not _card_is_full(error):
                        raise
                logger.warning("[audio] no room on the card, the speech model starts on the processor")
                _empty_cache()
                return KPipeline(lang_code="a", repo_id=TTS_MODEL_ID, device="cpu")

            _state["tts"] = await asyncio.to_thread(_load_tts)
            last_used3: dict[str, float] = _state["last_used"]  # type: ignore[assignment]
            last_used3["tts"] = time.time()
            return _state["tts"]

        def _load_music():
            from transformers import AutoProcessor, MusicgenForConditionalGeneration

            proc = AutoProcessor.from_pretrained(MUSIC_MODEL_ID)
            model = MusicgenForConditionalGeneration.from_pretrained(
                MUSIC_MODEL_ID,
                torch_dtype="float16" if _device() == "cuda" else "float32",
            ).to(_device())
            return {"model": model, "processor": proc, "device": _device()}

        _state["music"] = await asyncio.to_thread(_load_music)
        last_used4: dict[str, float] = _state["last_used"]  # type: ignore[assignment]
        last_used4["music"] = time.time()
        return _state["music"]
    finally:
        loading.discard(name)


async def _idle_unload_once() -> None:
    """One sweep: unload whichever model has sat idle past IDLE_UNLOAD_S."""
    now = time.time()
    for name in ("tts", "music"):
        active = _state[name] is not None or (name == "tts" and voice_clone.loaded())
        limit = TTS_IDLE_UNLOAD_S if name == "tts" else IDLE_UNLOAD_S
        idle = now - _state["last_used"][name]  # type: ignore[index]
        if active and limit > 0 and idle > limit:
            logger.info(f"[audio] idle timeout ({limit}s) -> unloading {name}")
            await _unload_model(name)
        elif name == "tts" and voice_clone.loaded() and idle > IDLE_UNLOAD_S:
            # Kokoro stays; the much larger cloner does not.
            voice_clone.unload()
            logger.info(f"[audio] idle timeout ({IDLE_UNLOAD_S}s) -> unloaded the voice cloner, kept kokoro")
    if (
        _state.get("music_cpu") is not None
        and not _state.get("music_busy")
        and now - _state["last_used"].get("music_cpu", 0.0) > IDLE_UNLOAD_S  # type: ignore[union-attr]
    ):
        _state["music_cpu"] = None
        logger.info("[audio] idle timeout -> dropped the cpu music model")


async def _idle_unloader() -> None:
    while True:
        await asyncio.sleep(15)
        # One failed unload must not end the task: with it gone, an idle model
        # would hold the GPU until the next restart.
        try:
            await _idle_unload_once()
        except Exception:
            logger.exception("[audio] idle unload sweep failed")


_idle_unload_task: asyncio.Task | None = None


@app.on_event("startup")
async def _startup() -> None:
    global _idle_unload_task
    _idle_unload_task = asyncio.create_task(_idle_unloader())
    logger.info("[audio] audio-server up (models load lazily on first use)")


# --------------------------------------------------------------------------- #
# Health                                                                       #
# --------------------------------------------------------------------------- #


@app.get("/health")
@app.get("/api/status")
async def health():
    free_mb, total_mb = _free_vram_mb()
    return {
        "status": "ok",
        "service": "audio-server",
        "uptime_s": round(time.time() - app_start, 1),
        "tts": {
            "model": TTS_MODEL_ID,
            "loaded": _state["tts"] is not None,
            "voices": KOKORO_VOICES,
        },
        # Kept apart from tts.voices: those are the 24 kHz Kokoro voices the
        # podcast mixer offers; a Piper voice speaks at its own rate.
        "piper": _piper_status(),
        "clone": {
            "engine": "openvoice-v2",
            "loaded": voice_clone.loaded(),
            "profiles": len(voice_clone.list_profiles()),
        },
        "music": {
            "model": MUSIC_MODEL_ID,
            "loaded": _state["music"] is not None,
            "max_duration_s": MAX_MUSIC_SECONDS,
            "max_song_s": MAX_SONG_SECONDS,
            "presets": MUSIC_PRESETS,
            "sings": bool(SONG_ENGINE_URL),
            "queued": len(_music_order),
            "busy": bool(_state.get("music_busy")),
        },
        "vram_free_mb": free_mb,
        "vram_total_mb": total_mb,
    }


# --------------------------------------------------------------------------- #
# Voice / TTS                                                                  #
# --------------------------------------------------------------------------- #


DEFAULT_SENTENCE_PAUSE_S = float(os.getenv("TTS_SENTENCE_PAUSE_S", "0.32"))
DEFAULT_PARAGRAPH_PAUSE_S = float(os.getenv("TTS_PARAGRAPH_PAUSE_S", "0.7"))
DEFAULT_GROUP_CHARS = int(os.getenv("TTS_GROUP_CHARS", "0"))
MAX_GROUP_CHARS = 400

def _trim_and_fade(audio, sr: int, threshold: float = 0.004, margin_s: float = 0.03, fade_s: float = 0.008):
    """Trim edge silence to a consistent margin and apply short fades to avoid clicks."""
    import numpy as np

    loud = np.flatnonzero(np.abs(audio) > threshold)
    if loud.size == 0:
        return audio[:0]
    margin = int(margin_s * sr)
    audio = audio[max(loud[0] - margin, 0):min(loud[-1] + margin, len(audio))].copy()
    n = min(int(fade_s * sr), len(audio) // 2)
    if n > 0:
        ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
        audio[:n] *= ramp
        audio[-n:] *= ramp[::-1]
    return audio


@app.post("/api/tts/normalize")
async def api_tts_normalize(request: Request):
    """Preview what the narrator will actually read (after lexicon + normalization)."""
    data = await request.json()
    text = str(data.get("text", ""))
    normalized = tts_text.normalize(text)
    return {"text": normalized, "sentences": [s for p in tts_text.paragraphs(normalized) for s in tts_text.sentences(p)]}


# --------------------------------------------------------------------------- #
# Custom voices (OpenVoice V2 tone color on top of Kokoro)                     #
# --------------------------------------------------------------------------- #


@app.get("/api/voices/prompts")
async def api_voice_prompts():
    """Read-aloud script for building a custom voice; every prompt is required."""
    return {"prompts": voice_clone.PROMPTS, "min_total_speech_s": voice_clone.MIN_TOTAL_SPEECH_S}


@app.get("/api/voices")
async def api_voices_list():
    return {"voices": voice_clone.list_profiles()}


def _base_voice_renderer(pipe, sr: int):
    import numpy as np

    def render(script: str, in_voice: str):
        return np.concatenate(_speak(pipe, script, voice=in_voice, speed=1.0)), sr

    return render


async def _measure_base_voices(pid: str, tau: float) -> None:
    """Try every base voice for a cloned speaker, letting other speech in between two of them.

    The results are kept on disk, so `pair_base_voice` afterwards only reads and ranks them. Done under
    one lock, this search kept the assistant from saying anything for more than three minutes.
    """
    for voice in KOKORO_VOICES:
        try:
            if voice_clone.get_profile(pid).get("pinned_base_voice"):
                return
            pipe = await _ensure_model("tts")
            async with _lock:
                await asyncio.to_thread(
                    voice_clone.converted_voice_f0, pid, voice, _base_voice_renderer(pipe, 24000), tau
                )
        except KeyError:
            return  # The voice was deleted in the meantime.
        except Exception as exc:
            logger.warning(f"[audio] could not try base voice {voice} for {pid}: {exc}")


@app.post("/api/voices")
async def api_voices_create(request: Request):
    """{name, consent: true, recordings: [{prompt_id, audio_b64}]} -> profile with quality report."""
    data = await request.json()
    if data.get("consent") is not True:
        return JSONResponse({"error": "confirm this is your voice or that the speaker agreed to be cloned"},
                            status_code=400)
    try:
        recordings = [(str(r.get("prompt_id", "")), base64.b64decode(r["audio_b64"]))
                      for r in data.get("recordings") or []]
    except Exception:
        return JSONResponse({"error": "recordings must be [{prompt_id, audio_b64}]"}, status_code=400)
    missing = [p["id"] for p in voice_clone.PROMPTS if p["id"] not in {pid for pid, _ in recordings}]
    if missing:
        return JSONResponse({"error": f"missing recordings for: {', '.join(missing)}"}, status_code=400)
    try:
        async with _lock:
            meta = await asyncio.to_thread(voice_clone.create_profile, str(data.get("name", "")), recordings)
            _state["last_used"]["tts"] = time.time()  # type: ignore[index]
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=422)
    except Exception as e:
        logger.exception("custom voice creation failed")
        return JSONResponse({"error": f"custom voice creation failed: {e}"}, status_code=500)
    finally:
        _empty_cache()
    # Find the base voice that suits this speaker now, so the first narration does not wait for it.
    search = asyncio.create_task(_measure_base_voices(meta["id"], voice_clone.DEFAULT_TAU))
    _pairing_tasks.add(search)
    search.add_done_callback(_pairing_tasks.discard)
    return {"voice": meta}


@app.post("/api/voices/learn")
async def api_voices_learn(request: Request):
    """{consent: true, profile_id?, name?, clips: [{id?, audio_b64, mime?, transcript, duration_s?, source?}]}
    -> build (or refresh) a custom voice profile from learned clips.

    A clip that is not usable (bad WAV, too short, silent, low speech ratio,
    low SNR, clipping, duplicate, missing transcript) is skipped with a
    reason instead of failing the request. Nothing about a clip (audio,
    base64, transcript, id) is logged.
    """
    data = await request.json()
    if not isinstance(data, dict) or data.get("consent") is not True:
        return JSONResponse({"error": "confirm this is your voice or that the speaker agreed to be cloned"},
                            status_code=400)
    clips_raw = data.get("clips")
    if not isinstance(clips_raw, list) or not clips_raw:
        return JSONResponse({"error": "clips must be a non-empty list"}, status_code=400)
    if len(clips_raw) > voice_clone.LEARN_MAX_CLIPS:
        return JSONResponse({"error": f"learn accepts at most {voice_clone.LEARN_MAX_CLIPS} clips, got {len(clips_raw)}"},
                            status_code=400)
    profile_id = data.get("profile_id")
    if profile_id is not None and not isinstance(profile_id, str):
        return JSONResponse({"error": "profile_id must be a string"}, status_code=400)
    name = data.get("name")
    if name is not None and not isinstance(name, str):
        return JSONResponse({"error": "name must be a string"}, status_code=400)
    clips = []
    declared = 0.0
    for i, c in enumerate(clips_raw):
        if not isinstance(c, dict):
            return JSONResponse({"error": f"clip {i + 1} must be an object"}, status_code=400)
        audio_b64 = c.get("audio_b64")
        if not isinstance(audio_b64, str) or not audio_b64:
            return JSONResponse({"error": f"clip {i + 1} needs audio_b64"}, status_code=400)
        try:
            blob = base64.b64decode(audio_b64, validate=True)
        except Exception:
            return JSONResponse({"error": f"clip {i + 1} audio_b64 is not valid base64"}, status_code=400)
        if not blob:
            return JSONResponse({"error": f"clip {i + 1} audio_b64 decoded to zero bytes"}, status_code=400)
        if len(blob) > voice_clone.MAX_UPLOAD_BYTES:
            return JSONResponse({"error": f"clip {i + 1} is larger than {voice_clone.MAX_UPLOAD_BYTES // (1024 * 1024)} MB"},
                                status_code=400)
        if c.get("mime", "audio/wav") != "audio/wav":
            return JSONResponse({"error": f"clip {i + 1} mime must be 'audio/wav'"}, status_code=400)
        duration_s = c.get("duration_s")
        if duration_s is not None:
            if isinstance(duration_s, bool) or not isinstance(duration_s, (int, float)) or not duration_s > 0:
                return JSONResponse({"error": f"clip {i + 1} duration_s must be a positive number"}, status_code=400)
            declared += float(duration_s)
            if declared > voice_clone.LEARN_MAX_TOTAL_S:
                return JSONResponse({"error": f"learn accepts at most {voice_clone.LEARN_MAX_TOTAL_S:.0f}s of audio"},
                                    status_code=400)
        transcript = c.get("transcript")
        clips.append({"id": c.get("id"), "audio": blob,
                       "transcript": transcript if isinstance(transcript, str) else "",
                       "duration_s": duration_s, "source": c.get("source")})
    try:
        async with _lock:
            result = await asyncio.to_thread(voice_clone.learn_profile, profile_id, name, clips)
            _state["last_used"]["tts"] = time.time()  # type: ignore[index]
    except KeyError as e:
        return JSONResponse({"error": f"unknown profile '{e.args[0]}'"}, status_code=404)
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=422)
    except Exception as e:
        logger.exception("voice learn failed")
        return JSONResponse({"error": f"voice learn failed: {e}"}, status_code=500)
    finally:
        _empty_cache()
    return result


@app.patch("/api/voices/{pid}")
async def api_voices_update(pid: str, request: Request):
    """{name?, base_voice?} -> updated profile. Names are unique (case-insensitive).

    `base_voice` pins the Kokoro voice a clone renders from, which is the way
    to override the automatic pairing permanently rather than per request. Send
    null to clear the pin and go back to automatic.
    """
    data = await request.json()
    if "base_voice" not in data and "name" not in data:
        return JSONResponse({"error": "nothing to change; send name or base_voice"}, status_code=400)
    changes = {k: data[k] for k in ("name", "base_voice") if k in data}
    try:
        return {"voice": voice_clone.update_profile(pid, changes)}
    except KeyError:
        return JSONResponse({"error": f"unknown custom voice '{pid}'"}, status_code=404)
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=409)


@app.delete("/api/voices/{pid}")
async def api_voices_delete(pid: str):
    try:
        voice_clone.delete_profile(pid)
    except KeyError:
        return JSONResponse({"error": f"unknown custom voice '{pid}'"}, status_code=404)
    return {"deleted": pid}


# Identification lives beside the enrolment routes, not in the dashboard, because
# the comparison needs the reference encoder - which only exists in this
# container - and because Raven reaches it through the same tool surface.
#
# POST, not GET: the clip is audio. No route above claims POST /api/voices/{id},
# so these two paths are unambiguous.


def _clip_from(data: dict, key: str = "audio_b64") -> bytes:
    """Decode one base64 clip, with the same limits the enrolment path applies."""
    raw = data.get(key)
    if not isinstance(raw, str) or not raw:
        raise ValueError(f"{key} must be a base64-encoded audio clip")
    try:
        blob = base64.b64decode(raw, validate=True)
    except Exception as e:
        raise ValueError(f"{key} is not valid base64: {e}") from e
    if not blob:
        raise ValueError(f"{key} decoded to zero bytes")
    if len(blob) > voice_clone.MAX_UPLOAD_BYTES:
        raise ValueError(f"{key} is {len(blob) // 1048576} MB; the limit is {voice_clone.MAX_UPLOAD_BYTES // 1048576} MB")
    return blob


@app.post("/api/voices/identify")
async def api_voices_identify(request: Request):
    """{audio_b64, threshold?} -> every enrolled voice ranked, plus a verdict.

    `threshold` is optional: without it the floor is derived from the enrolled
    cohort's own intra-speaker spread, so an install that has never calibrated
    still returns an honest answer.
    """
    data = await request.json()
    try:
        clip = _clip_from(data)
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    threshold = data.get("threshold")
    if threshold is not None:
        try:
            threshold = float(threshold)
        except (TypeError, ValueError):
            return JSONResponse({"error": "threshold must be a number between 0 and 1"}, status_code=400)
        if not 0.0 <= threshold <= 1.0:
            return JSONResponse({"error": f"threshold must be between 0 and 1, got {threshold}"},
                                status_code=400)
    try:
        async with _lock:
            result = await asyncio.to_thread(voice_clone.identify, clip, threshold)
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=422)
    except Exception as e:
        logger.exception("voice identification failed")
        return JSONResponse({"error": f"voice identification failed: {e}"}, status_code=500)
    if not result.get("ok"):
        return JSONResponse(result, status_code=404 if "no enrolled voices" in str(result.get("error")) else 422)
    return result


@app.post("/api/voices/calibrate")
async def api_voices_calibrate(request: Request):
    """{clips: [{voice_id, audio_b64}]} -> own vs impostor scores, and a suggested threshold."""
    data = await request.json()
    raw_clips = data.get("clips")
    if not isinstance(raw_clips, list) or not raw_clips:
        return JSONResponse({"error": "clips must be a non-empty [{voice_id, audio_b64}] list"}, status_code=400)
    if len(raw_clips) > 20:
        return JSONResponse({"error": f"calibrate at most 20 clips at a time, got {len(raw_clips)}"}, status_code=400)
    clips = []
    for i, c in enumerate(raw_clips):
        if not isinstance(c, dict):
            return JSONResponse({"error": f"clip {i + 1} must be an object {{voice_id, audio_b64}}"}, status_code=400)
        try:
            clips.append((str(c.get("voice_id", "")), _clip_from(c)))
        except ValueError as e:
            return JSONResponse({"error": f"clip {i + 1}: {e}"}, status_code=400)
    try:
        async with _lock:
            result = await asyncio.to_thread(voice_clone.calibrate, clips)
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=422)
    except Exception as e:
        logger.exception("voice calibration failed")
        return JSONResponse({"error": f"voice calibration failed: {e}"}, status_code=500)
    if not result.get("ok"):
        return JSONResponse(result, status_code=404)
    return result


@app.post("/api/tts")
async def api_tts(request: Request):
    data = await request.json()
    text = str(data.get("text", "")).strip()
    if not text:
        return JSONResponse({"error": "text is required"}, status_code=400)
    if len(text) > MAX_TTS_CHARS:
        return JSONResponse({"error": f"text exceeds {MAX_TTS_CHARS} chars"}, status_code=400)
    # A comma-separated list blends voices (Kokoro averages the style vectors),
    # e.g. "am_michael,am_fenrir" for a warmer, steadier narrator.
    #
    # When a clone is in play and the caller named no voice, the base voice is
    # the server's decision, not the caller's: see `_base_voice_for` below. So
    # the absence of `voice` is recorded rather than defaulted away.
    voice_given = "voice" in data
    voice = str(data.get("voice") or "").replace(" ", "")
    piper_parts = [v for v in voice.split(",") if v.startswith(PIPER_PREFIX)] if voice else []
    if piper_parts and voice != piper_parts[0]:
        return JSONResponse(
            {"error": f"a Piper voice cannot be blended: '{voice}' mixes {', '.join(piper_parts)} "
                      "with other voices; send one piper:<name> on its own"},
            status_code=400,
        )
    unknown = [v for v in voice.split(",") if v not in KOKORO_VOICES] if voice and not piper_parts else []
    if voice_given and not voice:
        # An explicitly empty voice is a mistake worth reporting. The absence of
        # the key is not, because that is how a clone asks the server to pair.
        return JSONResponse({"error": "unknown voice ''"}, status_code=400)
    if unknown:
        return JSONResponse({"error": f"unknown voice '{','.join(unknown)}'"}, status_code=400)
    speed = float(data.get("speed", 1.0))
    if not 0.5 <= speed <= 2.0:
        return JSONResponse({"error": "speed must be within 0.5..2.0"}, status_code=400)
    sentence_pause = float(data.get("sentence_pause_s", DEFAULT_SENTENCE_PAUSE_S))
    paragraph_pause = float(data.get("paragraph_pause_s", DEFAULT_PARAGRAPH_PAUSE_S))
    if not (0.0 <= sentence_pause <= 3.0 and 0.0 <= paragraph_pause <= 5.0):
        return JSONResponse({"error": "pauses must be within 0..3s (sentence) and 0..5s (paragraph)"}, status_code=400)
    # 0 synthesizes sentence by sentence. A positive value hands Kokoro runs of
    # sentences up to that many characters so intonation flows between them;
    # see tts_text.phrase_groups.
    try:
        group_chars = int(data.get("group_chars", DEFAULT_GROUP_CHARS))
    except (TypeError, ValueError):
        return JSONResponse({"error": "group_chars must be an integer"}, status_code=400)
    if group_chars != 0 and not 80 <= group_chars <= MAX_GROUP_CHARS:
        return JSONResponse(
            {"error": f"group_chars must be 0 or within 80..{MAX_GROUP_CHARS}"}, status_code=400
        )
    peak_normalize = bool(data.get("peak_normalize", True))
    # "chunk" re-timbres each synthesized piece on its own; "paragraph" joins a
    # paragraph's Kokoro speech first and converts it in one pass, so the voice
    # cannot shift at the seams between pieces. Only matters with a clone.
    clone_unit = str(data.get("clone_unit", "chunk"))
    if clone_unit not in ("chunk", "paragraph"):
        return JSONResponse({"error": "clone_unit must be 'chunk' or 'paragraph'"}, status_code=400)
    # Measure the finished narration for echo and for shifts in the voice
    # (voice_clone.narration_checks). Off by default: it runs the reference
    # encoder over the whole render.
    run_checks = bool(data.get("checks", False))
    normalized = bool(data.get("normalize", True))
    if normalized:
        text = tts_text.normalize(text)
    # Optional custom voice: Kokoro speaks, OpenVoice re-timbres each sentence.
    clone_id = str(data.get("clone") or "").strip()
    if piper_parts:
        clone_keys = [k for k in ("clone", "clone_tau", "clone_seed", "clone_highband_hz", "clone_unit")
                      if data.get(k) is not None]
        if clone_keys:
            return JSONResponse(
                {"error": f"{', '.join(clone_keys)} cannot be used with a Piper voice: "
                          "custom voices are converted from Kokoro voices"},
                status_code=400,
            )
        return await _tts_piper(
            piper_parts[0][len(PIPER_PREFIX):], text, speed, sentence_pause, paragraph_pause,
            group_chars, peak_normalize, normalized,
        )
    clone_meta = None
    clone_tau = float(data.get("clone_tau", voice_clone.DEFAULT_TAU))
    # Keep the base voice's own audio above this frequency (voice_clone.band_blend).
    try:
        clone_highband = int(data.get("clone_highband_hz") or 0)
    except (TypeError, ValueError):
        return JSONResponse({"error": "clone_highband_hz must be an integer"}, status_code=400)
    if clone_highband and not voice_clone.HIGHBAND_MIN_HZ <= clone_highband <= voice_clone.HIGHBAND_MAX_HZ:
        return JSONResponse(
            {"error": f"clone_highband_hz must be 0 or within "
                      f"{voice_clone.HIGHBAND_MIN_HZ}..{voice_clone.HIGHBAND_MAX_HZ}"},
            status_code=400,
        )
    # The converter draws its latent from a Gaussian, once per sentence. Pinning
    # that draw is what makes a narration one voice; `null` opts back out. See
    # voice_clone.CONVERT_SEED.
    clone_seed = data.get("clone_seed", voice_clone.CONVERT_SEED)
    if clone_id:
        try:
            clone_meta = voice_clone.get_profile(clone_id)
        except KeyError:
            return JSONResponse({"error": f"unknown custom voice '{clone_id}'"}, status_code=404)
        if not 0.1 <= clone_tau <= 1.0:
            return JSONResponse({"error": "clone_tau must be within 0.1..1.0"}, status_code=400)
        if clone_seed is not None:
            # `int(1.5)` is 1, which is a typo answered with a confident wrong
            # answer. A seed the caller did not mean is worse than no seed.
            try:
                as_int = int(clone_seed)
                exact = float(clone_seed) == as_int
            except (TypeError, ValueError):
                exact = False
            if not exact:
                return JSONResponse(
                    {"error": "clone_seed must be an integer or null"}, status_code=400
                )
            clone_seed = as_int
            if not 0 <= clone_seed < 2 ** 31:
                return JSONResponse(
                    {"error": "clone_seed must be within 0..2^31-1"}, status_code=400
                )

    t0 = time.perf_counter()
    try:
        pipe = await _ensure_model("tts")
    except Exception as e:
        logger.exception("TTS load failed")
        return JSONResponse({"error": f"TTS model failed to load: {e}"}, status_code=503)

    try:
        import numpy as np

        sr = 24000
        pieces: list = []
        n_chunks = 0
        pairing: dict | None = None

        _render = _base_voice_renderer(pipe, sr)
        if clone_meta and not voice:
            await _measure_base_voices(clone_id, clone_tau)

        # Synthesize sentence by sentence so Kokoro never splits mid-sentence at
        # its token limit, then join with controlled pauses and short fades.
        # Holding _lock keeps the idle unloader / music eviction from pulling
        # the model out from under a long narration.
        async with _lock:
            convert = None
            if clone_meta and not voice:
                # Nobody asked for a base voice, so the server picks the one that
                # needs no pitch correction: a phase vocoder over a whole
                # narration is the most audible thing in the pipeline, and asking
                # every client to know which Kokoro voice lands nearest which
                # speaker after conversion is a default nobody would get right. A
                # caller that does name a voice keeps it, and a pin on the profile
                # outranks the guess. The probe converts each candidate, so the
                # first request for a profile is slow; the results are cached.
                pairing = await asyncio.to_thread(
                    voice_clone.pair_base_voice, clone_id, _render, None, KOKORO_VOICES, clone_tau
                )
                voice = pairing["base_voice"] or DEFAULT_BASE_VOICE
            voice = voice or DEFAULT_BASE_VOICE
            if clone_meta:
                src_se = await asyncio.to_thread(voice_clone.source_se, voice, _render)
                tgt_se = voice_clone.target_se(clone_id)

                def convert(a):
                    return voice_clone.convert(a, sr, src_se, tgt_se, clone_tau, clone_seed,
                                               clone_highband or None)

            paragraphs = [
                tts_text.phrase_groups(paragraph, group_chars) if group_chars else tts_text.sentences(paragraph)
                for paragraph in tts_text.paragraphs(text)
            ]
            sounds = iter(await asyncio.to_thread(
                _speak_all, pipe, [unit for units in paragraphs for unit in units],
                voice=voice, speed=speed, split_pattern=None,
            ))
            for units in paragraphs:
                whole = convert is not None and clone_unit == "paragraph"
                spoken: list = []
                for _unit in units:
                    for audio in next(sounds):
                        if convert is not None and not whole:
                            audio = await asyncio.to_thread(convert, audio)
                        audio = _trim_and_fade(audio, sr)
                        if audio.size == 0:
                            continue
                        if spoken:
                            spoken.append(np.zeros(int(sentence_pause * sr), dtype=np.float32))
                        spoken.append(audio)
                        n_chunks += 1
                if not spoken:
                    continue
                block = np.concatenate(spoken)
                if whole:
                    block = _trim_and_fade(await asyncio.to_thread(convert, block), sr)
                    if block.size == 0:
                        continue
                if pieces:
                    pieces.append(np.zeros(int(paragraph_pause * sr), dtype=np.float32))
                pieces.append(block)
            _state["last_used"]["tts"] = time.time()  # type: ignore[index]
        if not pieces:
            return JSONResponse({"error": "TTS produced no audio"}, status_code=502)
        merged = np.concatenate(pieces)
        # Pitch is not something the converter guarantees: it re-timbres the whole
        # utterance and where it lands depends on the base voice in a way that is
        # not predictable from that voice's own pitch, which is why the default
        # base voice above is chosen by converting candidates rather than by
        # reading their register. Correct the merged result once rather than each
        # sentence - it is the same shift for all of them, and one vocoder pass
        # over the whole utterance is cheaper and more consistent than one per
        # chunk. See voice_clone.correct_pitch.
        clone_meta_out = None
        if clone_meta:
            target_f0 = clone_meta.get("median_f0_hz")
            try:
                merged, pitch_report = await asyncio.to_thread(
                    voice_clone.correct_pitch, merged, sr, target_f0
                )
            except Exception as exc:
                # `correct_pitch` is total by contract, but the audio is already
                # made and a caller must never lose it to a measurement failure.
                logger.warning(f"[audio] pitch correction raised: {exc}")
                pitch_report = {"corrected": False, "reason": f"pitch correction failed: {exc}"}
            try:
                similarity = await asyncio.to_thread(
                    voice_clone.clone_similarity, merged, sr, clone_id
                )
            except Exception as exc:
                logger.warning(f"[audio] clone similarity raised: {exc}")
                similarity = None
            spread = clone_meta.get("intraspeaker_spread")
            clone_meta_out = {
                "id": clone_id,
                "name": clone_meta["name"],
                "tau": clone_tau,
                "highband_hz": clone_highband or None,
                # Whether the converter's latent draw was pinned. Unseeded means
                # a different timbre on every sentence, which is the sound of a
                # narrator who cannot hold a voice.
                "seed": clone_seed,
                "seeded": clone_seed is not None,
                # How the base voice was chosen, and what it cost in pitch.
                # `pitch.applied_semitones` above is the ground truth; this is
                # the explanation, so a listener who thinks the voice sounds
                # wrong can see which part of the chain to blame.
                "base_voice": voice,
                "base_voice_source": (
                    "requested" if voice_given else "paired"
                ) if clone_meta else None,
                "base_voice_pairing": pairing,
                "pitch": pitch_report,
                # Measured, not asserted: how close the result sounds to the
                # enrolled voice, next to how close the speaker's own
                # re-recordings sound to each other. A listener who thinks the
                # clone is wrong can read which half of that pair is at fault.
                "similarity": similarity,
                "intraspeaker_spread": spread,
                "as_close_as_their_own_re_recordings": (
                    None if similarity is None or spread is None else similarity >= spread
                ),
                "note": (
                    "OpenVoice transfers tone colour onto a Kokoro voice. It "
                    "reproduces timbre and (after pitch correction) pitch, not "
                    "the speaker's accent, rhythm or phrasing."
                ),
            }
        checks = None
        if run_checks:
            try:
                async with _lock:
                    checks = await asyncio.to_thread(voice_clone.narration_checks, merged, sr)
            except Exception as exc:
                logger.warning(f"[audio] narration checks raised: {exc}")
                checks = {"note": f"checks failed: {exc}"}
        # Lead-in/out padding so players don't clip the first/last syllable.
        pad = np.zeros(int(0.15 * sr), dtype=np.float32)
        merged = np.concatenate([pad, merged, pad])
        elapsed = time.perf_counter() - t0
        duration = len(merged) / float(sr)
        wav = await asyncio.to_thread(_wav_bytes, merged, sr, peak_normalize)
        b64 = base64.b64encode(wav).decode("ascii")
        _empty_cache()
        return {
            "audio_b64": b64,
            "mime": "audio/wav",
            "meta": {
                "engine": "kokoro",
                "model": TTS_MODEL_ID,
                "voice": voice,
                "speed": speed,
                "duration_s": round(duration, 2),
                "sample_rate": sr,
                "elapsed_s": round(elapsed, 2),
                "rtf": round(elapsed / max(duration, 1e-6), 4),
                "chars": len(text),
                "chunks": n_chunks,
                "sentence_pause_s": sentence_pause,
                "paragraph_pause_s": paragraph_pause,
                "group_chars": group_chars,
                "clone_unit": clone_unit,
                "peak_normalized": peak_normalize,
                "normalized": normalized,
                "clone": clone_meta_out,
                "checks": checks,
            },
        }
    except Exception as e:
        logger.exception("TTS generation failed")
        return JSONResponse({"error": f"TTS generation failed: {e}"}, status_code=500)


async def _tts_piper(name: str, text: str, speed: float, sentence_pause: float, paragraph_pause: float,
                     group_chars: int, peak_normalize: bool, normalized: bool):
    """POST /api/tts for `voice: "piper:<name>"`; same response shape as Kokoro."""
    t0 = time.perf_counter()
    try:
        async with _piper_lock:
            pv = await asyncio.to_thread(_load_piper, name)
    except PiperUnavailable as exc:
        return JSONResponse({"error": str(exc)}, status_code=503)
    except KeyError:
        known = [PIPER_PREFIX + n for n in _piper_names()]
        return JSONResponse(
            {"error": f"unknown voice '{PIPER_PREFIX}{name}'; Piper voices in {PIPER_VOICES_DIR}: "
                      f"{', '.join(known) or 'none'}",
             "piper_voices": known},
            status_code=400,
        )
    except Exception as exc:
        logger.exception("Piper voice load failed")
        return JSONResponse({"error": f"Piper voice '{name}' failed to load: {exc}"}, status_code=503)

    try:
        import numpy as np

        spoken_text = _piper_text(text)
        sr = 0
        pieces: list = []
        n_chunks = 0
        # One voice object is not safe to share across threads, so a voice
        # synthesizes one request at a time. Piper is far faster than real time.
        async with _piper_lock:
            for paragraph in tts_text.paragraphs(spoken_text):
                units = (
                    tts_text.phrase_groups(paragraph, group_chars)
                    if group_chars
                    else tts_text.sentences(paragraph)
                )
                spoken: list = []
                for sentence in units:
                    audio, sr = await asyncio.to_thread(_piper_synth, pv, sentence, speed)
                    audio = _trim_and_fade(audio, sr)
                    if audio.size == 0:
                        continue
                    if spoken:
                        spoken.append(np.zeros(int(sentence_pause * sr), dtype=np.float32))
                    spoken.append(audio)
                    n_chunks += 1
                if not spoken:
                    continue
                if pieces:
                    pieces.append(np.zeros(int(paragraph_pause * sr), dtype=np.float32))
                pieces.append(np.concatenate(spoken))
        if not pieces:
            return JSONResponse({"error": "TTS produced no audio"}, status_code=502)
        pad = np.zeros(int(0.15 * sr), dtype=np.float32)
        merged = np.concatenate([pad, *pieces, pad])
        elapsed = time.perf_counter() - t0
        duration = len(merged) / float(sr)
        wav = await asyncio.to_thread(_wav_bytes, merged, sr, peak_normalize)
        return {
            "audio_b64": base64.b64encode(wav).decode("ascii"),
            "mime": "audio/wav",
            "meta": {
                "engine": "piper",
                "model": name,
                "voice": PIPER_PREFIX + name,
                "speed": speed,
                "duration_s": round(duration, 2),
                "sample_rate": sr,
                "elapsed_s": round(elapsed, 2),
                "rtf": round(elapsed / max(duration, 1e-6), 4),
                "chars": len(spoken_text),
                "chunks": n_chunks,
                "sentence_pause_s": sentence_pause,
                "paragraph_pause_s": paragraph_pause,
                "group_chars": group_chars,
                "clone_unit": None,
                "peak_normalized": peak_normalize,
                "normalized": normalized,
                "clone": None,
                "checks": None,
            },
        }
    except Exception as e:
        logger.exception("Piper generation failed")
        return JSONResponse({"error": f"TTS generation failed: {e}"}, status_code=500)


# --------------------------------------------------------------------------- #
# Music                                                                        #
# --------------------------------------------------------------------------- #
#
# Every music request is a job on one queue, run one at a time: the card is
# shared with llama-server, and two generations (or a generation racing a TTS
# load) is how it ran out of memory. A job uses the GPU only when there is room
# for it next to the resident LLM and falls back to the CPU otherwise, or when
# the GPU runs out mid-song: slower, but the song arrives instead of a 500.
# A song (structure + up to MAX_SONG_SECONDS) is built section by section by
# music_song; a plain clip is one call, as before.

MUSIC_GPU_MIN_FREE_MB = int(os.getenv("AUDIO_MUSIC_GPU_MIN_FREE_MB", "1400"))
MAX_SONG_SECONDS = float(os.getenv("AUDIO_MAX_SONG_S", "240"))
MUSIC_JOB_KEEP_S = int(os.getenv("AUDIO_MUSIC_JOB_KEEP_S", "1800"))
MAX_QUEUED_MUSIC_JOBS = 8

_music_jobs: dict[str, dict] = {}
_music_order: list[str] = []  # queued job ids, oldest first
_music_wakeup: asyncio.Event | None = None
_music_worker_task: asyncio.Task | None = None


def _is_oom(exc: BaseException) -> bool:
    return "out of memory" in str(exc).lower() or type(exc).__name__ == "OutOfMemoryError"


async def _ensure_music_cpu():
    """A CPU copy of MusicGen, kept apart from the GPU one so TTS never evicts it."""
    if _state.get("music_cpu") is None:

        def _load():
            from transformers import AutoProcessor, MusicgenForConditionalGeneration

            proc = AutoProcessor.from_pretrained(MUSIC_MODEL_ID)
            model = MusicgenForConditionalGeneration.from_pretrained(MUSIC_MODEL_ID, torch_dtype="float32").to("cpu")
            return {"model": model, "processor": proc, "device": "cpu"}

        logger.info("[audio] loading music on cpu (GPU has no room next to the LLM)")
        _state["music_cpu"] = await asyncio.to_thread(_load)
    _state["last_used"]["music_cpu"] = time.time()  # type: ignore[index]
    return _state["music_cpu"]


async def _music_bundle(force_cpu: bool = False):
    """(bundle, device) for the next generation."""
    if _device() != "cuda":
        return await _ensure_model("music"), "cpu"  # no GPU at all: the one model is on the CPU
    if not force_cpu:
        if _state["music"] is not None:
            return await _ensure_model("music"), "cuda"
        free_mb, _ = _free_vram_mb()
        if free_mb is None or free_mb >= MUSIC_GPU_MIN_FREE_MB:
            try:
                return await _ensure_model("music"), "cuda"
            except Exception as e:
                if not _is_oom(e):
                    raise
                logger.warning(f"[audio] music did not fit on the GPU ({e}); using cpu")
                await _unload_model("music")
        else:
            logger.info(f"[audio] {free_mb} MB VRAM free (< {MUSIC_GPU_MIN_FREE_MB}); music on cpu")
    return await _ensure_music_cpu(), "cpu"


def _generate_clip(bundle: dict, prompt: str, seconds: float, context, knobs: dict):
    """One MusicGen call: new audio only, continuing ``context`` when given."""
    import numpy as np
    import torch

    model, proc = bundle["model"], bundle["processor"]
    sr = model.config.audio_encoder.sampling_rate
    kwargs: dict = {"text": [prompt], "padding": True, "return_tensors": "pt"}
    context_tokens = 0
    if context is not None and len(context):
        kwargs.update(audio=[np.asarray(context, dtype=np.float32)], sampling_rate=sr)
        context_tokens = int(len(context) / sr * 50) + 1
    inputs = proc(**kwargs).to(bundle.get("device") or _device())
    half = getattr(torch, "float16", None)
    if context_tokens and half is not None and getattr(model, "dtype", None) == half and "input_values" in inputs:
        inputs["input_values"] = inputs["input_values"].half()
    max_tokens = max(1, min(int(seconds * 50), 1500 - context_tokens))
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=True,
            temperature=knobs["temperature"],
            guidance_scale=knobs["guidance_scale"],
            top_k=knobs["top_k"],
        )
    arr = out[0, 0].float().cpu().numpy().astype(np.float32)
    if context_tokens:
        arr = arr[len(context) :]  # the output repeats the prompt audio first
    return arr, sr, max_tokens


def _music_job_view(job: dict, with_audio: bool = True) -> dict:
    view = {k: v for k, v in job.items() if k not in ("audio_b64", "files", "future", "request")}
    if job["status"] == "queued":
        view["position"] = _music_order.index(job["id"]) + 1 if job["id"] in _music_order else None
    if with_audio and job.get("audio_b64"):
        view["audio_b64"] = job["audio_b64"]
        view["mime"] = "audio/wav"
    if with_audio and job.get("files"):
        view["files"] = job["files"]
    return view


class _SongEngineAway(RuntimeError):
    """The song engine is not there right now; MusicGen can still do it."""


def _ask_song_engine(req: dict):
    """(samples as [frame, channel], rate, details) from the song engine."""
    import urllib.error
    import urllib.request

    import numpy as np

    caption = req["prompt"]
    if req["kind"] == "song" and req.get("structure"):
        caption += ". Structure: " + ", ".join(req["structure"])
    order = {"caption": caption, "lyrics": req["lyrics"], "duration": max(req["duration_s"], SONG_ENGINE_MIN_S)}
    for name in ("seed", "vocal_language", "bpm", "keyscale", *SONG_CHANGE_FIELDS):
        if req.get(name) is not None:
            order[name] = req[name]
    if req.get("task_type"):
        order["caption"] = req["prompt"]
        order.pop("duration")  # the song that exists says how long it is
    call = urllib.request.Request(
        f"{SONG_ENGINE_URL}/v1/audio/music", json.dumps(order).encode(), {"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(call, timeout=1800) as answer:
            wav, details = answer.read(), json.loads(base64.b64decode(answer.headers.get("X-Song") or "e30="))
    except urllib.error.HTTPError as error:
        raise _SongEngineAway(f"{error.code}: {error.read().decode(errors='replace')[:300]}") from error
    except OSError as error:
        raise _SongEngineAway(str(error)) from error
    with wave.open(io.BytesIO(wav), "rb") as sound:
        rate, channels = sound.getframerate(), sound.getnchannels()
        samples = np.frombuffer(sound.readframes(sound.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    samples = samples.reshape(-1, channels)
    if req.get("change") == "separate":
        return samples, rate, details  # as loud as it is in the song, so the parts can be mixed again
    # The engine fills the scale to the top; between two samples a speaker or an MP3 would go over it.
    samples = samples * min(1.0, 0.84 / max(float(np.abs(samples).max(initial=0.0)), 1e-6))
    if req.get("task_type"):
        return samples, rate, details
    wanted = int(req["duration_s"] * rate)
    if len(samples) > wanted and req["duration_s"] < SONG_ENGINE_MIN_S:
        samples = samples[:wanted].copy()
        if not req.get("loop"):
            fade = min(rate, wanted // 4)
            samples[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)[:, None]
    return samples, rate, details


#: A piece shorter than this part of what was asked for is composed again, with the next seed.
SONG_LONG_ENOUGH = 0.85
SONG_TRIES = 3


def _song_as_long_as_asked(req: dict):
    """Like ``_ask_song_engine``, without silence at the end and not much shorter than asked for.

    The engine sometimes brings a piece to its end early: a jingle of 10 seconds lasted 5.7 (Dec 2026).
    """
    import music_song

    best, order = None, dict(req)
    for _ in range(SONG_TRIES):
        try:
            samples, rate, details = _ask_song_engine(order)
        except _SongEngineAway:
            if best is None:
                raise
            break
        if req.get("loop") or req.get("task_type"):
            return samples, rate, details
        samples = music_song.without_empty_end(samples, rate)
        if best is None or len(samples) > len(best[0]):
            best = (samples, rate, details)
        if len(samples) >= SONG_LONG_ENOUGH * req["duration_s"] * rate:
            break
        seed = order.get("seed") if order.get("seed") is not None else details.get("seed")
        order["seed"] = int(seed) + 1 if seed is not None else None
    return best


async def _song_from_engine(job: dict) -> None:
    import music_song

    req = job["request"]
    started = time.perf_counter()
    apart = req.get("change") == "separate"
    job["progress"] = {"done": 0, "total": 1, "section": "taking it apart" if apart else "composing"}
    try:
        samples, rate, details = await asyncio.to_thread(_song_as_long_as_asked, req)
    except _SongEngineAway as error:
        # A restart in between (Dec 2026) is over in seconds. The other engine is no match for this one.
        logger.warning(f"[audio] song engine: {error}; asked once more in {SONG_ENGINE_AGAIN_S:g} s")
        await asyncio.sleep(SONG_ENGINE_AGAIN_S)
        samples, rate, details = await asyncio.to_thread(_song_as_long_as_asked, req)
    loop_meta: dict = {}
    if req.get("loop"):
        import audio_loops

        samples, info = await asyncio.to_thread(audio_loops.loop_to_bars, samples, rate)
        loop_meta = {"loop": True, **info.to_dict()}
    if not apart:
        samples = await asyncio.to_thread(music_song.evenly_loud, samples, rate)
    wav = await asyncio.to_thread(_wav_bytes, samples, rate, False)
    words = await asyncio.to_thread(_words_heard, req, wav)
    elapsed, duration = time.perf_counter() - started, len(samples) / rate
    job["progress"] = {"done": 1, "total": 1, "section": "done"}
    job["audio_b64"] = base64.b64encode(wav).decode("ascii")
    job["meta"] = {
        "engine": details.get("engine", "ace-step"), "model": details.get("synth_model") or "ACE-Step 1.5",
        "prompt": req["prompt"][:200], "kind": req.get("change") or req["kind"], "track": req.get("track"), "structure": req.get("structure"),
        "requested_duration_s": req["duration_s"], "duration_s": round(duration, 2), "sample_rate": rate,
        "channels": samples.shape[1], "seed": details.get("seed"), "lyrics": details.get("lyrics"),
        "key": details.get("keyscale"), "device": " + ".join(details.get("cards") or []), "fell_back_to_cpu": False,
        "elapsed_s": round(elapsed, 2), "rtf": round(elapsed / max(duration, 1e-6), 4),
        **({"bpm": details["bpm"]} if details.get("bpm") else {}), **({"words": words} if words else {}), **loop_meta,
    }


def _words_heard(req: dict, wav: bytes) -> dict | None:
    """How many of the given words can be made out in the song: with it, versions of one song can be compared."""
    import listening

    if not listening.LISTENER or req.get("change") in ("separate", "add") or not listening.plain(req.get("lyrics") or ""):
        return None
    try:
        return listening.compared(req["lyrics"], listening.hear(wav))
    except (OSError, ValueError) as error:
        logger.warning(f"[audio] the words of a song could not be checked: {error}")
        return None


async def _sheets_of_a_song(job: dict) -> None:
    """Chords and notes of the song: the voice is taken out on the cards, the rest is work for the processor."""
    import audio_edit
    import music_sheets

    req, started = job["request"], time.perf_counter()
    job["progress"] = {"done": 0, "total": 2, "section": "taking the voice out"}
    part = {**req, "change": "separate", "task_type": SONG_CHANGES["separate"], "track": "vocals", "lyrics": INSTRUMENTAL}
    try:
        voice, rate, details = await asyncio.to_thread(_ask_song_engine, part)
    except _SongEngineAway as error:
        logger.warning(f"[audio] song engine: {error}; asked once more in {SONG_ENGINE_AGAIN_S:g} s")
        await asyncio.sleep(SONG_ENGINE_AGAIN_S)
        voice, rate, details = await asyncio.to_thread(_ask_song_engine, part)
    job["progress"] = {"done": 1, "total": 2, "section": "writing the notes"}
    with tempfile.TemporaryDirectory(prefix="sheets-") as name:
        folder = Path(name)
        song, song_rate = await asyncio.to_thread(audio_edit.samples_of_bytes, base64.b64decode(req["source_b64"]))
        (folder / "song.wav").write_bytes(await asyncio.to_thread(_wav_bytes, song, song_rate, False))
        (folder / "voice.wav").write_bytes(await asyncio.to_thread(_wav_bytes, voice, rate, False))
        (folder / "order.json").write_text(json.dumps({name: req.get(name) for name in ("title", "lyrics", "bpm")}), encoding="utf-8")
        process = await asyncio.create_subprocess_exec(
            sys.executable, music_sheets.__file__, name, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        )
        _, errors = await process.communicate()
        if process.returncode:
            lines = errors.decode(errors="replace").strip().splitlines()
            logger.error("[audio] writing the notes of a song: %s", " | ".join(lines[-6:]))
            raise RuntimeError(f"the notes could not be written: {lines[-1].removeprefix('ValueError: ')[:200] if lines else 'stopped'}")
        job["files"] = {one: base64.b64encode((folder / one).read_bytes()).decode("ascii") for one in music_sheets.FILES}
        report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    job["progress"] = {"done": 2, "total": 2, "section": "done"}
    job["meta"] = {"engine": "sheets", "kind": "sheets", "duration_s": round(req["duration_s"], 2), "device": " + ".join(details.get("cards") or []),
                   "elapsed_s": round(time.perf_counter() - started, 2), "report": report}


def _ask_for_talk(order: dict) -> dict:
    """{lines: [{audio_b64}], details} from the proxy, which clears both cards for it."""
    import urllib.error
    import urllib.request

    call = urllib.request.Request(f"{SONG_ENGINE_URL}/v1/audio/talk", json.dumps(order).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(call, timeout=TALK_TIMEOUT_S) as answer:
            return json.loads(answer.read())
    except urllib.error.HTTPError as error:
        raise _SongEngineAway(f"{error.code}: {error.read().decode(errors='replace')[:300]}") from error
    except OSError as error:
        raise _SongEngineAway(str(error)) from error


#: One order for the voices: long enough to be worth making room on the cards, short enough for others to get a turn in between.
TALK_PIECE_CHARS, TALK_MAX_TAKES = 4000, 5


async def _speak_lines(job: dict, talk: dict, voices: dict[str, bytes]) -> list[list[bytes]]:
    """Every take of every line. ``voices`` is how each person sounds; a voice made from a description is added to it."""
    import talk_voices

    takes = talk.get("takes") or 1
    wanted = [(at, {"speaker": line["speaker"], "text": line["text"], "how": line.get("how") or "", "follow": line.get("follow"),
                    "seed": int(line.get("seed") or talk["speakers"][line["speaker"]].get("seed") or 7) + 101 * take})
              for at, line in enumerate(talk["lines"]) if line.get("text") and not line.get("kept") for take in range(takes)]
    said: list[list[bytes]] = [[] for _ in talk["lines"]]
    done = 0
    while done < len(wanted):
        piece, size = [], 0
        while done + len(piece) < len(wanted) and (not piece or size + len(wanted[done + len(piece)][1]["text"]) <= TALK_PIECE_CHARS):
            piece.append(wanted[done + len(piece)])
            size += len(piece[-1][1]["text"])
        job["progress"] = {"done": done, "total": len(wanted), "section": "speaking"}
        speakers = {}
        for name in dict.fromkeys(line["speaker"] for _, line in piece):
            voice = talk["speakers"][name]
            speakers[name] = {"ref_b64": base64.b64encode(voices[name]).decode(), "ref_text": voice.get("ref_text") or talk_voices.SAMPLE_TEXT} if name in voices else voice
        order = {"speakers": speakers, "lines": [line for _, line in piece]}
        for again in range(3):
            try:
                answer = await asyncio.to_thread(_ask_for_talk, order)
                break
            except _SongEngineAway as error:
                if again == 2:
                    raise RuntimeError(f"the conversation could not be spoken: {error}") from error
                # What was already said is kept by the voices, so asking again goes on from there.
                logger.warning(f"[audio] conversation: {error}; asked again in {SONG_ENGINE_AGAIN_S:g} s")
                await asyncio.sleep(SONG_ENGINE_AGAIN_S)
        for (at, _), one in zip(piece, answer["lines"], strict=True):
            said[at].append(base64.b64decode(one["audio_b64"]))
        for name, sample in (answer.get("voices") or {}).items():
            voices.setdefault(name, base64.b64decode(sample))
        job["request"]["details"] = answer.get("details") or {}
        done += len(piece)
    return said


async def _best_takes(talk: dict, said: list[list[bytes]], voices: dict[str, bytes]) -> dict:
    """Which take of each line is used, and which of its words were heard. A fault here never loses the recording."""
    import listening

    spoken = [at for at, takes in enumerate(said) if takes]
    with tempfile.TemporaryDirectory(prefix="takes-") as name:
        folder, people = Path(name), {}
        for number, (who, sound) in enumerate(voices.items()):
            people[who] = f"voice-{number}.wav"
            (folder / people[who]).write_bytes(sound)
        lines = []
        for at in spoken:
            files = [f"{at:03d}-{take}.wav" for take in range(len(said[at]))]
            for file, sound in zip(files, said[at], strict=True):
                (folder / file).write_bytes(sound)
            lines.append({"speaker": talk["lines"][at]["speaker"], "text": talk["lines"][at]["text"], "takes": files})
        (folder / "takes.json").write_text(json.dumps({"voices": people, "lines": lines}), encoding="utf-8")
        process = await asyncio.create_subprocess_exec(
            sys.executable, listening.__file__, name, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "AUDIO_DEVICE": "cpu"})
        out, errors = await process.communicate()
    if process.returncode:
        logger.error("[audio] listening to the takes: %s", " | ".join(errors.decode(errors="replace").strip().splitlines()[-4:]))
        return {"lines": {at: {"take": 0, "takes": len(said[at])} for at in spoken}, "warnings": ["The takes could not be compared, so the first one of each line is used."]}
    found = json.loads(out.decode().strip().splitlines()[-1])
    return {"lines": dict(zip(spoken, found["lines"], strict=True)), "warnings": found["warnings"]}


async def _spoken_conversation(job: dict) -> None:
    """A podcast or a scene: every line in its person's voice, music between them, joined into one sound.

    A line with ``kept`` and a voice with ``kept`` are cut out of ``source_b64``, the ``voices.flac`` of an earlier
    recording, so that only what was changed is spoken again.
    """
    import numpy as np

    import audio_edit
    import talk_voices

    talk, started, rate = job["request"]["talk"], time.perf_counter(), audio_edit.RATE
    job["progress"] = {"done": 0, "total": 1, "section": "speaking"}
    earlier = base64.b64decode(job["request"].get("source_b64") or "")
    old = {hz: (await asyncio.to_thread(audio_edit.samples_of_bytes, earlier, hz))[0].mean(axis=1) for hz in (rate, TALK_KEPT_RATE)} if earlier else {}

    def cut(place: list, hz: int):
        sound = old[hz][int(place[0] * hz):int(place[1] * hz)]
        if len(sound) < hz // 20:
            raise RuntimeError("a line that should stay is not in the earlier recording; record it again")
        return sound

    async def samples(sound: bytes, hz: int):
        return (await asyncio.to_thread(audio_edit.samples_of_bytes, sound, hz))[0].mean(axis=1)

    voices = {name: base64.b64decode(voice["ref_b64"]) for name, voice in talk["speakers"].items() if voice.get("ref_b64")}
    voices |= {name: await asyncio.to_thread(audio_edit.flac_of, cut(voice["kept"], TALK_KEPT_RATE), TALK_KEPT_RATE)
               for name, voice in talk["speakers"].items() if voice.get("kept")}
    for name, sound in voices.items():  # told now, not after an hour of speaking
        try:
            await samples(sound, TALK_KEPT_RATE)
        except ValueError as error:
            raise RuntimeError(f"{name}: the recording of this voice is no sound file") from error
    said = await _speak_lines(job, talk, voices)
    job["progress"] = {**job["progress"], "section": "choosing the best takes"}
    best = await _best_takes(talk, said, voices)
    lines: list = []
    keep: list = []  # one voice after the other, to be cut out again when the recording is changed
    places, at = [], 0.0

    def kept(sound) -> list[float]:
        nonlocal at
        place = [round(at, 3), round(at + len(sound) / TALK_KEPT_RATE, 3)]
        keep.append(sound)
        at += len(sound) / TALK_KEPT_RATE
        return place

    for number, line in enumerate(talk["lines"]):
        if line.get("music"):
            tune, _ = await asyncio.to_thread(audio_edit.samples_of_bytes, base64.b64decode(talk["sounds"][line["music"]]), rate)
            first, last = int((line.get("from_s") or 0) * rate), int(line["to_s"] * rate) if line.get("to_s") else len(tune)
            if len(tune[first:last]) < rate // 2:
                raise RuntimeError(f"line {number + 1}: {line['music']} has nothing between those seconds")
            lines.append({"music": line["music"], "samples": tune[first:last], "under": line.get("under")})
            places.append({})
            continue
        if line.get("kept"):
            lines.append((line["speaker"], cut(line["kept"], rate)))
            places.append({"kept": kept(cut(line["kept"], TALK_KEPT_RATE)), "again": False})
            continue
        sound = said[number][best["lines"][number]["take"]]
        lines.append((line["speaker"], await samples(sound, rate)))
        places.append({"kept": kept(await samples(sound, TALK_KEPT_RATE)), **best["lines"][number]})
    whole, times = await asyncio.to_thread(talk_voices.joined, lines, rate)
    plain = await asyncio.to_thread(_wav_bytes, whole, rate, False)
    done, about = await asyncio.to_thread(audio_edit.mix, {"tracks": [{"audio_b64": base64.b64encode(plain).decode()}], "lufs": TALK_LUFS, "format": "wav"})
    people = {name: kept(await samples(sound, TALK_KEPT_RATE)) for name, sound in voices.items()}
    details = job["request"].pop("details", {})
    job["audio_b64"] = base64.b64encode(done).decode("ascii")
    job["files"] = {"voices.flac": base64.b64encode(await asyncio.to_thread(audio_edit.flac_of, np.concatenate(keep), TALK_KEPT_RATE)).decode("ascii")}
    job["progress"] = {"done": 1, "total": 1, "section": "done"}
    job["meta"] = {"engine": details.get("engine"), "model": "Breeze TTS 2", "kind": "talk", "duration_s": about["duration_s"], "sample_rate": rate,
                   "channels": 2, "lufs": about["lufs"], "device": " + ".join(details.get("cards") or []), "elapsed_s": round(time.perf_counter() - started, 2),
                   "lines": [{**when, **more} for when, more in zip(times, places, strict=True)], "voices": people, "warnings": best["warnings"]}


async def _run_music_job(job: dict) -> None:
    import music_song

    req = job["request"]
    if req["kind"] == "talk":
        return await _spoken_conversation(job)
    if req.get("change") == "sheets":
        return await _sheets_of_a_song(job)
    if SONG_ENGINE_URL:
        try:
            return await _song_from_engine(job)
        except _SongEngineAway as error:
            if req.get("task_type"):
                raise RuntimeError(f"the song could not be changed: {error}") from error
            if req["lyrics"] != INSTRUMENTAL:
                # MusicGen cannot sing: an instrumental piece would not be what was asked for.
                raise RuntimeError(f"the song engine could not make this: {error}") from error
            logger.warning(f"[audio] song engine: {error}; MusicGen makes this one")
    knobs = {k: req[k] for k in ("temperature", "guidance_scale", "top_k")}
    t0 = time.perf_counter()
    try:
        bundle, device = await _music_bundle()
    except Exception as e:
        raise RuntimeError(f"music model failed to load: {e}") from e
    used = {device}
    fell_back = False

    def progress(done: int, total: int, section: str) -> None:
        job["progress"] = {"done": done, "total": total, "section": section}

    if req.get("seed") is not None:
        _torch().manual_seed(int(req["seed"]))

    sr_holder: dict = {}
    tokens: list[int] = []

    def generate(prompt: str, seconds: float, context):
        nonlocal bundle, device, fell_back
        try:
            arr, sr, n = _generate_clip(bundle, prompt, seconds, context, knobs)
        except Exception as e:
            if device != "cuda" or not _is_oom(e):
                raise
            # The LLM grew into the room this job counted on: finish on the CPU.
            logger.warning(f"[audio] music ran out of GPU memory mid-job ({e}); continuing on cpu")
            _empty_cache()
            bundle = asyncio.run_coroutine_threadsafe(_music_bundle(force_cpu=True), loop).result()[0]
            device, fell_back = "cpu", True
            used.add("cpu")
            arr, sr, n = _generate_clip(bundle, prompt, seconds, context, knobs)
        sr_holder["sr"] = sr
        tokens.append(n)
        return arr

    loop = asyncio.get_running_loop()
    if req["kind"] == "song":
        plan = music_song.plan_song(req["prompt"], req["duration_s"], req.get("structure"))
        job["sections"] = [s.name for s in plan.sections]
        sr = bundle["model"].config.audio_encoder.sampling_rate
        arr = await asyncio.to_thread(music_song.render_song, plan, sr, generate, progress)
    else:
        progress(0, 1, "clip")
        arr = await asyncio.to_thread(generate, req["prompt"], req["duration_s"], None)
        progress(1, 1, "done")
    sr = sr_holder.get("sr") or bundle["model"].config.audio_encoder.sampling_rate
    loop_meta: dict = {}
    if req.get("loop"):
        import audio_loops

        # Cut to whole bars (when there is a steady beat) and fold the tail into the head, once:
        # the caller gets the loop, never a clip to loop again.
        arr, info = await asyncio.to_thread(audio_loops.loop_to_bars, arr, sr)
        loop_meta = {"loop": True, **info.to_dict()}
    wav = await asyncio.to_thread(_wav_bytes, arr, sr)
    _empty_cache()
    elapsed = time.perf_counter() - t0
    duration = len(arr) / float(sr)
    job["audio_b64"] = base64.b64encode(wav).decode("ascii")
    job["meta"] = {
        "engine": "musicgen",
        "model": MUSIC_MODEL_ID,
        "prompt": req["prompt"][:200],
        "kind": req["kind"],
        "structure": job.get("sections"),
        "requested_duration_s": req["duration_s"],
        "duration_s": round(duration, 2),
        "sample_rate": sr,
        "tokens": sum(tokens),
        "seed": req.get("seed"),
        "temperature": knobs["temperature"],
        "guidance_scale": knobs["guidance_scale"],
        "device": "+".join(sorted(used)),
        "fell_back_to_cpu": fell_back,
        "elapsed_s": round(elapsed, 2),
        "rtf": round(elapsed / max(duration, 1e-6), 4),
        **loop_meta,
    }


async def _music_worker(wakeup: asyncio.Event) -> None:
    while True:
        if not _music_order:
            wakeup.clear()
            await wakeup.wait()
            continue
        job = _music_jobs[_music_order.pop(0)]
        job["status"] = "running"
        job["started_at"] = time.time()
        _state["music_busy"] = True
        try:
            await _run_music_job(job)
            job["status"] = "done"
        except Exception as e:
            logger.exception("Music generation failed")
            job["status"] = "error"
            job["error"] = str(e) if "failed to load" in str(e) else f"music generation failed: {e}"
        finally:
            _state["music_busy"] = False
            job["finished_at"] = time.time()
            fut = job.get("future")
            if fut is not None and not fut.done():
                fut.set_result(None)
        cutoff = time.time() - MUSIC_JOB_KEEP_S
        for jid in [j for j, v in _music_jobs.items() if v.get("finished_at") and v["finished_at"] < cutoff]:
            _music_jobs.pop(jid, None)


def _ensure_music_worker() -> asyncio.Event:
    """The worker for this event loop (a fresh loop, as in tests, gets its own)."""
    global _music_worker_task, _music_wakeup
    loop = asyncio.get_running_loop()
    if _music_worker_task is None or _music_worker_task.done() or _music_worker_task.get_loop() is not loop:
        _music_wakeup = asyncio.Event()
        _music_worker_task = loop.create_task(_music_worker(_music_wakeup))
    assert _music_wakeup is not None
    return _music_wakeup


#: What the song engine reads as "no voice".
INSTRUMENTAL = "[Instrumental]"
MAX_LYRICS_CHARS = 6000


def _parse_lyrics(value) -> str:
    """The words to sing. Nothing: instrumental. "auto": the engine writes them."""
    text = str(value or "").strip()
    if len(text) > MAX_LYRICS_CHARS:
        raise ValueError(f"lyrics may have at most {MAX_LYRICS_CHARS} characters")
    if text and not SONG_ENGINE_URL:
        raise ValueError("singing needs the song engine (SONG_ENGINE_URL), which is not set up here")
    return "" if text.lower() == "auto" else text or INSTRUMENTAL


def _parse_music_request(data: dict, song: bool) -> dict:
    prompt = str(data.get("prompt", data.get("tags", ""))).strip()
    if not prompt:
        raise ValueError("prompt is required")
    limit = MAX_SONG_SECONDS if song else MAX_MUSIC_SECONDS
    duration_s = float(data.get("duration_s", 90 if song else 10))
    if not 2 <= duration_s <= limit:
        raise ValueError(f"duration_s must be within 2..{limit:g}")
    req = {
        "kind": "song" if song else "clip",
        "prompt": prompt,
        "duration_s": duration_s,
        "temperature": float(data.get("temperature", 1.0)),
        "guidance_scale": float(data.get("guidance_scale", 3.0)),
        "top_k": int(data.get("top_k", 250)),
        "seed": data.get("seed"),
        "lyrics": _parse_lyrics(data.get("lyrics")),
        "vocal_language": data.get("language") or None,
        "bpm": int(data["bpm"]) if data.get("bpm") else None,
        "keyscale": data.get("key") or None,
    }
    if not song and "loop" in data:
        if not isinstance(data["loop"], bool):
            raise ValueError("loop must be true or false")
        req["loop"] = data["loop"]
    if song:
        import music_song

        req["structure"] = music_song.resolve_structure(data.get("structure"))
        music_song.plan_song(prompt, duration_s, req["structure"])  # validates lengths now, not mid-queue
    return req


#: How a song that exists may be changed -> what the engine calls it.
SONG_CHANGES = {"style": "cover-nofsq", "section": "repaint", "longer": "repaint", "add": "lego", "separate": "separate",
                "accompany": "complete", "sheets": "separate"}
SONG_CHANGE_FIELDS = ("task_type", "track", "repainting_start", "repainting_end", "audio_cover_strength", "source_b64")
SONG_TRACKS = ("vocals", "backing_vocals", "drums", "bass", "guitar", "keyboard", "percussion", "strings", "synth",
               "fx", "brass", "woodwinds")


def _parse_song_change(data: dict) -> dict:
    """{change, source_b64, ...}: the request for the engine, checked before it waits in the queue.

    ``style``      the same song in the style of ``prompt``; ``closeness`` 0..1 says how near it stays
    ``section``    ``from_s``..``to_s`` new, with ``lyrics`` for the whole song
    ``longer``     ``seconds`` more at the end, or in front with ``at: "start"``
    ``add``        one more ``track`` (guitar, strings, backing_vocals...) to go with the song
    ``separate``   only that ``track`` out of the song: vocals, drums, bass, guitar, keyboard, or
                   instruments (everything but the voice)
    ``accompany``  a band (``track``) around a single voice or instrument
    ``sheets``     its chords and sheet music (music_sheets.py), with ``lyrics`` as sung, ``title`` and maybe ``bpm``
    """
    import audio_edit

    if not SONG_ENGINE_URL:
        raise ValueError("changing a song needs the song engine (SONG_ENGINE_URL), which is not set up here")
    change = str(data.get("change") or "")
    if change not in SONG_CHANGES:
        raise ValueError(f"change must be one of {', '.join(SONG_CHANGES)}")

    def number(name: str, default: float | None = None) -> float:
        value = data.get(name, default)
        if value is None:
            raise ValueError(f"{name} is required for '{change}'")
        try:
            return float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be a number") from None

    source = str(data.get("source_b64") or "").rpartition(",")[2]
    try:
        length = audio_edit.seconds_of_bytes(base64.b64decode(source, validate=True))
    except audio_edit.EditError as error:
        raise ValueError("source_b64 must be a WAV or MP3 file") from error
    if not 2 <= length <= MAX_SONG_SECONDS:
        raise ValueError(f"the song must last 2..{MAX_SONG_SECONDS:g} seconds, this one lasts {length:.0f}")
    prompt = str(data.get("prompt") or "").strip()
    if not prompt and change in ("style", "section", "longer"):
        raise ValueError("prompt is required: describe how it should sound")
    req: dict = {"kind": "song", "change": change, "task_type": SONG_CHANGES[change], "source_b64": source, "prompt": prompt,
                 "duration_s": length, "seed": data.get("seed"), "lyrics": _parse_lyrics(data.get("lyrics")),
                 "vocal_language": data.get("language") or None}
    if change == "style":
        closeness = number("closeness", 0.4)
        if not 0 <= closeness <= 1:
            raise ValueError("closeness must be within 0..1")
        req["audio_cover_strength"] = closeness
    elif change == "section":
        start, end = number("from_s"), number("to_s")
        if not 0 <= start < end <= length + 0.5:
            raise ValueError(f"from_s and to_s must lie within the song (0..{length:.1f}), in that order")
        req.update(repainting_start=start, repainting_end=min(end, length))
    elif change == "longer":
        seconds = number("seconds")
        if not 1 <= seconds <= MAX_SONG_SECONDS - length:
            raise ValueError(f"seconds must be within 1..{MAX_SONG_SECONDS - length:.0f} for this song")
        front = str(data.get("at") or "end") == "start"
        req.update(repainting_start=-seconds if front else length, repainting_end=0.0 if front else length + seconds)
        req["duration_s"] = length + seconds
    elif change == "sheets":
        if length < 8:
            raise ValueError("the song must last at least 8 seconds to hear its beat and chords")
        words = str(data.get("lyrics") or "").strip()
        req.update(lyrics="" if words.lower() in ("auto", INSTRUMENTAL.lower()) else words[:20000], title=str(data.get("title") or "Song").strip()[:120])
        if data.get("bpm") is not None:
            req["bpm"] = number("bpm")
            if not 30 <= req["bpm"] <= 300:
                raise ValueError("bpm must be within 30..300")
    else:
        import music_parts

        names = [part.strip().lower() for part in str(data.get("track") or "").split("|")]
        known = tuple(music_parts.PARTS) if change == "separate" else SONG_TRACKS
        if any(name not in known for name in names) or (change == "separate" and len(names) > 1):
            raise ValueError(f"track must be one of {', '.join(known)}")
        req["track"] = " | ".join(names)
    return req


#: Two hundred lines take a while, and a voice in the house may interrupt them.
TALK_TIMEOUT_S = 7200


def _parse_talk(order: object, source_b64: str = "") -> dict:
    """{speakers, lines} as ``/v1/audio/talk`` takes them, checked before they wait in the queue.

    More than there: ``takes`` (1 to 5, the best one of each line is used), lines that are music (``{"music": name,
    "from_s", "to_s", "under"}`` with the file in ``sounds``), and ``kept: [from, to]`` for lines and voices that
    stay as they are in ``source_b64``, the voices.flac of an earlier recording.
    """
    import talk_voices

    if not SONG_ENGINE_URL:
        raise ValueError("lifelike voices need the proxy (SONG_ENGINE_URL), which is not set up here")
    if not isinstance(order, dict):
        raise ValueError("talk must be {speakers, lines}")
    voices = order.get("speakers") if isinstance(order.get("speakers"), dict) else {}
    lines = order.get("lines") if isinstance(order.get("lines"), list) else []
    sounds = order.get("sounds") if isinstance(order.get("sounds"), dict) else {}
    try:  # a recording counts as a voice here; the server that speaks opens it
        takes = int(order.get("takes") or 1)
        spoken = [line for line in lines if not line.get("music")]
        for number, line in enumerate(lines, 1):
            if line.get("music") and line["music"] not in sounds:
                raise ValueError(f"line {number}: the music '{line['music']}' did not come with the order")
            if line.get("music") and line.get("to_s") and float(line["to_s"]) <= float(line.get("from_s") or 0):
                raise ValueError(f"line {number}: the music must end after it begins")
        for one in (*voices.values(), *spoken):
            if one.get("kept") and (not source_b64 or not 0 <= float(one["kept"][0]) < float(one["kept"][1])):
                raise ValueError("kept needs [from, to] in the earlier recording, and that recording in source_b64")
        talk_voices.check({"lines": spoken, "speakers": {
            name: {**voice, "ref": "x", "ref_text": voice.get("ref_text") or "x"} if voice.get("ref_b64") or voice.get("kept") else voice for name, voice in voices.items()}})
    except (AttributeError, TypeError, IndexError, KeyError) as error:
        raise ValueError(f"talk must be {{speakers: {{name: {{how}}}}, lines: [{{speaker, text}}]}}: {error}") from error
    return {"kind": "talk", "source_b64": source_b64, "talk": {
        "speakers": voices, "lines": lines, "sounds": sounds, "takes": max(1, min(TALK_MAX_TAKES, takes))}}


def _enqueue_music(req: dict, with_future: bool = False) -> dict:
    if len(_music_order) >= MAX_QUEUED_MUSIC_JOBS:
        raise OverflowError(f"{len(_music_order)} songs are already waiting; try again in a few minutes")
    import uuid

    job = {"id": uuid.uuid4().hex[:12], "status": "queued", "created_at": time.time(), "request": req,
           "progress": {"done": 0, "total": 0, "section": "queued"}}
    if with_future:
        job["future"] = asyncio.get_running_loop().create_future()
    _music_jobs[job["id"]] = job
    _music_order.append(job["id"])
    _ensure_music_worker().set()
    return job


@app.post("/api/music")
async def api_music(request: Request):
    """One clip (<= MAX_MUSIC_SECONDS), answered when it is ready.

    Goes through the same queue as songs, so it waits its turn rather than
    competing for the GPU.
    """
    try:
        req = _parse_music_request(await request.json(), song=False)
        job = _enqueue_music(req, with_future=True)
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    except OverflowError as e:
        return JSONResponse({"error": str(e)}, status_code=503)
    await job["future"]
    if job["status"] != "done":
        status = 503 if "failed to load" in job.get("error", "") else 500
        return JSONResponse({"error": job.get("error", "music generation failed")}, status_code=status)
    return {"audio_b64": job["audio_b64"], "mime": "audio/wav", "meta": job["meta"]}


@app.post("/api/music/jobs")
async def api_music_job_create(request: Request):
    """Queue a whole song: {prompt, duration_s (<= MAX_SONG_SECONDS), structure?, ...}.

    ``structure`` is a preset (song, short, ballad, pop, loop) or a list of
    sections (intro, verse, pre-chorus, chorus, bridge, solo, outro).
    With ``talk`` ({speakers, lines}, see talk_voices.py) it is a spoken conversation, joined into one sound.
    With ``change`` and ``source_b64`` a song that exists is changed, see ``_parse_song_change``.
    """
    try:
        data = await request.json()
        if data.get("talk"):
            req = _parse_talk(data["talk"], str(data.get("source_b64") or ""))
        elif data.get("change"):
            req = await asyncio.to_thread(_parse_song_change, data)
        else:
            req = _parse_music_request(data, song=True)
        job = _enqueue_music(req)
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    except OverflowError as e:
        return JSONResponse({"error": str(e)}, status_code=503)
    return JSONResponse(_music_job_view(job), status_code=202)


@app.get("/api/music/jobs/{job_id}")
async def api_music_job_get(job_id: str):
    job = _music_jobs.get(job_id)
    if job is None:
        return JSONResponse({"error": "no such music job (finished jobs are kept 30 minutes)"}, status_code=404)
    return _music_job_view(job)


@app.delete("/api/music/jobs/{job_id}")
async def api_music_job_cancel(job_id: str):
    job = _music_jobs.get(job_id)
    if job is None:
        return JSONResponse({"error": "no such music job"}, status_code=404)
    if job["status"] != "queued":
        return JSONResponse({"error": f"the job is {job['status']} and cannot be cancelled"}, status_code=409)
    _music_order.remove(job_id)
    job["status"] = "cancelled"
    job["finished_at"] = time.time()
    return _music_job_view(job)


@app.post("/song")
async def part_of_a_song(request: Request):
    """{source_b64, track}: that part of the song as a WAV, details in X-Song, like the song engine answers.

    Only the proxy asks here, after it has cleared both cards (its /v1/audio/music).
    """
    import music_parts

    data = await request.json()
    part = str(data.get("track") or "")
    if part not in music_parts.PARTS:
        raise HTTPException(status_code=400, detail=f"track must be one of {', '.join(music_parts.PARTS)}")
    if _state.get("parting") is not None:
        raise HTTPException(status_code=503, detail="another song is being taken apart")
    with tempfile.TemporaryDirectory(prefix="parts-") as folder:
        song, out = Path(folder) / "song", Path(folder) / "part.wav"
        song.write_bytes(base64.b64decode(data["source_b64"]))
        _state["parting"] = process = await asyncio.create_subprocess_exec(
            sys.executable, music_parts.__file__, str(song), part, str(out),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        try:
            said, errors = await process.communicate()
        finally:
            _state["parting"] = None
            if process.returncode is None:
                process.kill()
        if process.returncode:
            lines = errors.decode(errors="replace").strip().splitlines()
            logger.error("[audio] taking a song apart: %s", " | ".join(lines[-3:]))
            raise HTTPException(status_code=503, detail=f"the song could not be taken apart: {lines[-1][:200] if lines else 'stopped'}")
        wav = out.read_bytes()
    details = said.decode().strip().splitlines()[-1]
    return Response(wav, media_type="audio/wav", headers={"X-Song": base64.b64encode(details.encode()).decode()})


@app.delete("/song")
async def stop_taking_apart() -> dict:
    process = _state.get("parting")
    if process is not None:
        process.kill()  # type: ignore[attr-defined]
    return {"stopped": process is not None}


@app.post("/talk")
async def conversation(request: Request):
    """{speakers, lines}, see talk_voices: every line as a WAV of its own, {lines: [{audio_b64}], voices, details};
    ``voices`` is how the described people sound, to go on with exactly the same ones.

    Only the proxy asks here, after it has cleared both cards (its /v1/audio/talk). When a voice
    interrupts, the finished lines stay in a folder and the same order goes on from there.
    """
    import talk_voices

    data = await request.json()
    recordings: dict[str, bytes] = {}
    try:
        for index, voice in enumerate((data.get("speakers") or {}).values()):
            if voice.get("ref_b64"):
                sound = base64.b64decode(voice.pop("ref_b64"), validate=True)
                voice["ref"] = f"ref-{index}-{hashlib.sha256(sound).hexdigest()[:16]}.wav"
                recordings[voice["ref"]] = sound
            else:
                voice.pop("ref", None)  # a name of a file on this server is not a caller's to choose
        order = talk_voices.check(data)
    except (ValueError, AttributeError, TypeError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    if _state.get("talking") is not None:
        raise HTTPException(status_code=503, detail="another conversation is being spoken")
    folder = TALK_FOLDER / talk_voices.folder_name(order)
    if TALK_FOLDER.is_dir():
        for old in TALK_FOLDER.iterdir():
            if old != folder and time.time() - old.stat().st_mtime > TALK_KEPT_S:
                shutil.rmtree(old, ignore_errors=True)
    folder.mkdir(parents=True, exist_ok=True)
    for name, sound in recordings.items():
        (folder / name).write_bytes(sound)
    (folder / "order.json").write_text(json.dumps(order), encoding="utf-8")
    _state["talking"] = process = await asyncio.create_subprocess_exec(
        sys.executable, TALK_PROGRAM, str(folder / "order.json"), str(folder),
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    try:
        said, errors = await process.communicate()
    finally:
        _state["talking"] = None
        if process.returncode is None:
            process.kill()
    if process.returncode:
        lines = errors.decode(errors="replace").strip().splitlines()
        logger.error("[audio] speaking a conversation: %s", " | ".join(lines[-14:]))
        raise HTTPException(status_code=503, detail=f"the conversation could not be spoken: {lines[-1][:200] if lines else 'stopped'}")
    spoken = [{"audio_b64": base64.b64encode((folder / f"{number:03d}.wav").read_bytes()).decode()} for number in range(len(order["lines"]))]
    samples = {name: folder / f"voice-{index}.wav" for index, name in enumerate(order["speakers"])}
    made = {name: base64.b64encode(file.read_bytes()).decode() for name, file in samples.items() if file.is_file()}
    shutil.rmtree(folder, ignore_errors=True)
    return {"lines": spoken, "voices": made, "details": json.loads(said.decode().strip().splitlines()[-1])}


@app.delete("/talk")
async def stop_the_conversation() -> dict:
    process = _state.get("talking")
    if process is not None:
        process.kill()  # type: ignore[attr-defined]
    return {"stopped": process is not None}


@app.post("/api/music/sheets")
async def api_music_sheets(request: Request):
    """Change sheet music by hand: {score (its song.json), changes}, see music_sheets.edited. Answers with all files."""
    import music_sheets

    def work(data: dict) -> dict:
        if not isinstance(data.get("score"), dict) or not isinstance(data.get("changes"), dict):
            raise ValueError("score and changes are needed")
        with tempfile.TemporaryDirectory(prefix="sheets-") as name:
            score = music_sheets.edited(data["score"], data["changes"])
            music_sheets.write(Path(name), score)
            return {"files": {one: base64.b64encode((Path(name) / one).read_bytes()).decode("ascii") for one in music_sheets.FILES}, "report": score["report"]}

    try:
        return await asyncio.to_thread(work, await request.json())
    except (ValueError, TypeError) as error:
        return JSONResponse({"error": str(error)}, status_code=400)


@app.post("/api/music/mix")
async def api_music_mix(request: Request):
    """Several sound files become one: {tracks: [{audio_b64, start_s, gain_db, ...}], format, lufs}, see audio_edit."""
    import audio_edit

    try:
        sound, meta = await asyncio.to_thread(audio_edit.mix, await request.json())
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    return {"audio_b64": base64.b64encode(sound).decode("ascii"), "mime": meta["mime"], "meta": meta}


@app.post("/api/unload")
async def api_unload():
    a = await _unload_model("tts")
    b = await _unload_model("music")
    return {"unloaded": [n for n, ok in (("tts", a), ("music", b)) if ok], "freed": True}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("AUDIO_PORT", "8082")))
