"""Positive generation against the alpaca audio-server.

Every variant is a ``(text, voice, speed)`` triple. A run is resumable: a
variant whose WAV already exists is skipped, and the JSONL manifest is rebuilt
from the plan so a partial run never leaves an inconsistent index. Requests are
rate limited because the audio-server shares one GPU lock with everything else
the household is doing.

``--dry-run`` performs no network call at all and prints the plan and counts.
"""

from __future__ import annotations

import base64
import hashlib
import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from wakeword.audio import duration_s, read_wav, write_wav_16k
from wakeword.config import audio_server_url

#: Must match ``KOKORO_VOICES`` in audio_server.py; a unit test reads that list
#: with ``ast`` so the two cannot drift silently.
KOKORO_VOICES: tuple[str, ...] = (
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
)

#: Phrasings from the plan. "Hay Jarvis" and "Hey Jarvi" teach near misses
#: without teaching a different wake word.
TEXTS: tuple[str, ...] = ("Hey Jarvis", "Hey, Jarvis", "Hey Jarvis!", "Hay Jarvis", "Hey Jarvi")
SPEEDS: tuple[float, ...] = (0.8, 0.9, 1.0, 1.1, 1.2, 1.3)

#: Curated two-voice blends. The full cross product is available with
#: ``--blends all``; the default keeps a first pass inside one GPU hour.
DEFAULT_BLENDS: tuple[str, ...] = (
    "af_heart,af_bella",
    "af_heart,af_nicole",
    "af_bella,af_jessica",
    "af_jessica,af_sarah",
    "af_sarah,af_sky",
    "af_nicole,af_river",
    "af_kore,af_aoede",
    "bf_emma,af_heart",
    "bf_isabella,af_bella",
    "bf_lily,af_nicole",
    "af_heart,am_fenrir",
    "af_bella,am_michael",
    "af_jessica,am_eric",
    "am_eric,af_kore",
    "am_puck,af_heart",
    "am_santa,af_bella",
)


@dataclass(frozen=True)
class Variant:
    text: str
    voice: str
    speed: float

    @property
    def params(self) -> dict[str, Any]:
        return {"text": self.text, "voice": self.voice, "speed": round(float(self.speed), 3)}

    @property
    def id(self) -> str:
        digest = hashlib.sha1(json.dumps(self.params, sort_keys=True).encode()).hexdigest()[:12]
        return digest

    @property
    def filename(self) -> str:
        voice = "".join(ch if ch.isalnum() else "-" for ch in self.voice)[:40]
        return f"{voice}__{self.speed:.2f}__{self.id}.wav"


def _parse_speed(value: float | str) -> float:
    speed = round(float(value), 2)
    if not 0.5 <= speed <= 2.0:
        raise ValueError(f"speed {speed} is outside the audio-server range 0.5..2.0")
    return speed


def plan_variants(
    voices: Iterable[str] | None = None,
    texts: Sequence[str] | None = None,
    speeds: Iterable[float] | None = None,
    blends: Iterable[str] | None = None,
    piper_voices: Iterable[str] = (),
) -> list[Variant]:
    """The positive plan, stable and de-duplicated.

    ``voices`` are Kokoro singles, ``blends`` are comma-joined pairs, and
    ``piper_voices`` are bare Piper names (the ``piper:`` prefix is added).
    """
    chosen_texts = tuple(texts or TEXTS)
    chosen_speeds = tuple(_parse_speed(s) for s in (speeds or SPEEDS))
    if not chosen_texts:
        raise ValueError("at least one phrasing is required")
    spoken_voices: list[str] = list(voices or KOKORO_VOICES)
    spoken_voices.extend(blend.strip() for blend in (blends or ()) if blend.strip())
    spoken_voices.extend(f"piper:{name}" for name in piper_voices if name)
    seen: set[tuple[str, str, float]] = set()
    plan: list[Variant] = []
    for voice in spoken_voices:
        for text in chosen_texts:
            for speed in chosen_speeds:
                key = (text, voice, speed)
                if key in seen:
                    continue
                seen.add(key)
                plan.append(Variant(text=text, voice=voice, speed=speed))
    return plan


def all_blend_pairs(voices: Iterable[str] | None = None) -> list[str]:
    """Every unordered two-voice blend (the "all" option for a long run)."""
    names = list(voices or KOKORO_VOICES)
    pairs = []
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            pairs.append(f"{left},{right}")
    return pairs


class TTSUnavailable(RuntimeError):
    pass


def _urllib_poster(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    body = json.dumps(payload).encode()
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode())
    except urllib.error.HTTPError as exc:  # pragma: no cover - exercised only against a live server
        detail = exc.read().decode(errors="replace")[:500]
        raise TTSUnavailable(f"TTS answered {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:  # pragma: no cover - live path
        raise TTSUnavailable(f"TTS is unreachable: {exc.reason}") from exc


class TTSClient:
    """Small POST /api/tts client with an injectable transport for tests."""

    def __init__(
        self,
        base_url: str | None = None,
        timeout: float = 120.0,
        poster: Callable[[str, dict[str, Any], float], dict[str, Any]] | None = None,
    ) -> None:
        self.base_url = audio_server_url(base_url)
        self.timeout = timeout
        self._poster = poster or _urllib_poster

    def synth(self, variant: Variant) -> tuple[bytes, dict[str, Any]]:
        payload = build_request(variant)
        answer = self._poster(f"{self.base_url}/api/tts", payload, self.timeout)
        if not isinstance(answer, dict):
            raise TTSUnavailable("TTS answered a non-object body")
        if answer.get("error"):
            raise TTSUnavailable(str(answer["error"]))
        encoded = answer.get("audio_b64")
        if not encoded:
            raise TTSUnavailable("TTS answered no audio_b64")
        try:
            wav = base64.b64decode(encoded, validate=True)
        except Exception as exc:
            raise TTSUnavailable("TTS answered invalid base64 audio") from exc
        meta = answer.get("meta") if isinstance(answer.get("meta"), dict) else {}
        return wav, meta


def build_request(variant: Variant) -> dict[str, Any]:
    """The JSON body. ``normalize`` is off so "Hay Jarvis" stays literal."""
    return {
        "text": variant.text,
        "voice": variant.voice,
        "speed": variant.speed,
        "normalize": False,
        "sentence_pause_s": 0.0,
        "paragraph_pause_s": 0.0,
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_wav_bytes(path: Path, data: bytes, fallback_rate: int = 24000) -> dict[str, Any]:
    """Decode a WAV response without trusting its rate, then write 16 kHz mono."""
    import io
    import wave

    with wave.open(io.BytesIO(data), "rb") as wav:
        channels = wav.getnchannels()
        width = wav.getsampwidth()
        rate = wav.getframerate() or fallback_rate
        raw = wav.readframes(wav.getnframes())
    if width != 2:
        raise ValueError(f"TTS returned a {width * 8}-bit WAV; only 16-bit PCM is expected")
    import numpy as np

    samples = np.frombuffer(raw, dtype="<i2").astype("float32") / 32768.0
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    write_wav_16k(path, samples, rate)
    return {"source_sample_rate": rate, "seconds": round(samples.size / float(rate), 3)}


def generate_positives(
    out_dir: str | Path,
    variants: Sequence[Variant],
    client: TTSClient,
    min_interval: float = 0.25,
    limit: int | None = None,
    force: bool = False,
    dry_run: bool = False,
    manifest_name: str = "positives.jsonl",
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Generate missing variants and rewrite the manifest. Never raises per clip."""
    folder = Path(out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    manifest_path = folder / manifest_name
    records: list[dict[str, Any]] = []
    generated = skipped = failed = 0
    errors: list[dict[str, str]] = []
    pending = [variant for variant in variants if force or not (folder / variant.filename).is_file()]
    planned_new = len(pending) if limit is None else min(len(pending), max(0, limit))
    if dry_run:
        log(f"plan: {len(variants)} variants, {len(variants) - len(pending)} present, {planned_new} to generate")
        by_voice: dict[str, int] = {}
        for variant in variants:
            by_voice[variant.voice] = by_voice.get(variant.voice, 0) + 1
        log(f"voices: {len(by_voice)}; texts: {len({v.text for v in variants})}; speeds: "
            f"{len({v.speed for v in variants})}")
        return {
            "planned": len(variants),
            "to_generate": planned_new,
            "present": len(variants) - len(pending),
            "generated": 0,
            "skipped": 0,
            "failed": 0,
            "dry_run": True,
        }
    started = time.monotonic()
    last_request = 0.0
    for variant in variants:
        target = folder / variant.filename
        record: dict[str, Any] = {
            "id": variant.id,
            "file": variant.filename,
            **variant.params,
            "target_sample_rate": 16000,
        }
        if target.is_file() and not force:
            skipped += 1
            record.update({"bytes": target.stat().st_size, "sha256": _sha256(target)})
            records.append(record)
            continue
        if limit is not None and generated >= limit:
            records.append(record)
            continue
        delay = min_interval - (time.monotonic() - last_request)
        if delay > 0:
            time.sleep(delay)
        try:
            wav_bytes, meta = client.synth(variant)
            meta_written = _write_wav_bytes(target, wav_bytes, int(meta.get("sample_rate") or 24000))
            last_request = time.monotonic()
            generated += 1
            samples, rate = read_wav(target)
            record.update(meta_written)
            record.update({"bytes": target.stat().st_size, "sha256": _sha256(target), "seconds": duration_s(samples, rate)})
            records.append(record)
            log(f"wrote {variant.voice} {variant.speed:.2f} {variant.text!r} -> {variant.filename}")
        except Exception as exc:  # one bad voice must not stop the night
            failed += 1
            errors.append({"file": variant.filename, "error": str(exc)})
            record["error"] = str(exc)
            records.append(record)
            log(f"failed {variant.filename}: {exc}")
    manifest_path.write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
    )
    summary = {
        "planned": len(variants),
        "generated": generated,
        "skipped": skipped,
        "failed": failed,
        "seconds": round(time.monotonic() - started, 1),
        "manifest": str(manifest_path),
        "errors": errors,
    }
    (folder / "positives_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return summary


def load_manifest(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    if not source.is_file():
        return []
    records = []
    for line in source.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))
    return records
