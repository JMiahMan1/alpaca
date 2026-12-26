"""The mixing desk: several sound files become one, with ffmpeg on the processor.

A mix is a list of tracks. Every track may be cut, moved, faded, made louder or
softer, placed left or right, given another tempo or key, more bass or treble,
and some room. Nothing here needs a graphics card, so it never waits for one.
"""

from __future__ import annotations

import base64
import json
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

RATE = 48000
MAX_TRACKS = 40
MAX_BYTES = 400 * 1024 * 1024
MAX_SECONDS = 2 * 3600.0
TIMEOUT_S = 600
#: What music services play at; a mix is brought there unless told otherwise.
TARGET_LUFS = -14.0

FORMATS = {
    "wav": ("audio/wav", ["-c:a", "pcm_s16le"]),
    "flac": ("audio/flac", ["-c:a", "flac"]),
    "mp3": ("audio/mpeg", ["-c:a", "libmp3lame", "-q:a", "0"]),
}

#: Every knob of a track: name -> (lowest, highest, neutral).
KNOBS: dict[str, tuple[float, float, float]] = {
    "start_s": (0, MAX_SECONDS, 0), "from_s": (0, MAX_SECONDS, 0), "to_s": (0, MAX_SECONDS, 0),
    "gain_db": (-60, 24, 0), "pan": (-1, 1, 0), "fade_in_s": (0, 60, 0), "fade_out_s": (0, 60, 0),
    "tempo": (0.5, 2, 1), "semitones": (-12, 12, 0), "bass_db": (-24, 24, 0), "treble_db": (-24, 24, 0),
    "room": (0, 1, 0),
}


class EditError(ValueError):
    """The request cannot be done; the message says why."""


def _run(args: list[str]) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(args, capture_output=True, timeout=TIMEOUT_S, check=True)
    except subprocess.CalledProcessError as error:
        lines = error.stderr.decode(errors="replace").strip().splitlines()
        raise EditError(f"the sound could not be worked on: {lines[-1][:200] if lines else 'no reason given'}") from error
    except subprocess.TimeoutExpired as error:
        raise EditError(f"the mix took longer than {TIMEOUT_S} s") from error


def seconds_of(path: Path) -> float:
    try:
        told = json.loads(_run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                                "stream=codec_type:format=duration", "-of", "json", str(path)]).stdout)
        if not told.get("streams"):
            raise KeyError("no sound")
        return float(told["format"]["duration"])
    except (KeyError, ValueError) as error:
        raise EditError("one of the files is not a sound file") from error


def seconds_of_bytes(sound: bytes) -> float:
    with tempfile.NamedTemporaryFile(prefix="look-") as file:
        file.write(sound)
        file.flush()
        return seconds_of(Path(file.name))


def samples_of_bytes(sound: bytes, rate: int = 44100):
    """(samples as [frame, channel], rate) of a WAV, MP3 or anything else ffmpeg reads; two channels at most."""
    import numpy as np

    with tempfile.NamedTemporaryFile(prefix="song-") as file:
        file.write(sound)
        file.flush()
        asked = _run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=channels", "-of", "csv=p=0", file.name])
        # One channel stays one: made into two by ffmpeg, it would come back 3 dB softer.
        channels = min(2, int(asked.stdout.split()[0])) if asked.stdout.split() else 2
        raw = _run(["ffmpeg", "-nostdin", "-v", "error", "-i", file.name, "-ac", str(channels), "-ar", str(rate), "-f", "f32le", "-"]).stdout
    if not raw:
        raise EditError("the sound could not be read")
    return np.frombuffer(raw, dtype="<f4").reshape(-1, channels), rate


def flac_of(samples: Any, rate: int) -> bytes:
    """One channel of samples as FLAC: nothing is lost, at half the size of a WAV."""
    import numpy as np

    # Into a file, not a pipe: only there can ffmpeg go back and write how long it is, which some readers rely on.
    with tempfile.TemporaryDirectory(prefix="flac-") as folder:
        raw, done = Path(folder, "raw"), Path(folder, "done.flac")
        raw.write_bytes(np.asarray(samples, dtype="<f4").reshape(-1).tobytes())
        _run(["ffmpeg", "-nostdin", "-v", "error", "-f", "f32le", "-ar", str(rate), "-ac", "1", "-i", str(raw), "-c:a", "flac", "-sample_fmt", "s16", str(done)])
        return done.read_bytes()


def read_track(raw: Any, number: int) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise EditError(f"track {number} must be an object")
    track: dict[str, Any] = {}
    for name, (low, high, neutral) in KNOBS.items():
        try:
            value = float(raw[name]) if raw.get(name) is not None else neutral
        except (TypeError, ValueError):
            raise EditError(f"track {number}: {name} must be a number") from None
        if not low <= value <= high:
            raise EditError(f"track {number}: {name} must be within {low:g}..{high:g}")
        track[name] = value
    if track["to_s"] and track["to_s"] <= track["from_s"]:
        raise EditError(f"track {number}: to_s must be after from_s")
    try:
        track["sound"] = base64.b64decode(str(raw.get("audio_b64") or "").rpartition(",")[2], validate=True)
    except ValueError:
        raise EditError(f"track {number}: audio_b64 is not base64") from None
    if not track["sound"]:
        raise EditError(f"track {number}: audio_b64 is required")
    return track


def track_filters(track: dict[str, Any], length: float) -> tuple[str, float]:
    """(the ffmpeg filters of one track, where it ends in the mix)."""
    end = min(track["to_s"] or length, length)
    if track["from_s"] >= end:
        raise EditError(f"from_s ({track['from_s']:g}) is after the end of the file ({length:.1f} s)")
    out = (end - track["from_s"]) / track["tempo"]
    steps = [f"aresample={RATE}", "aformat=sample_fmts=fltp:channel_layouts=stereo",
             f"atrim={track['from_s']}:{end}", "asetpts=PTS-STARTPTS"]
    if track["tempo"] != 1 or track["semitones"]:
        steps.append(f"rubberband=tempo={track['tempo']}:pitch={2 ** (track['semitones'] / 12):.6f}:channels=together")
    if track["bass_db"]:
        steps.append(f"bass=g={track['bass_db']}")
    if track["treble_db"]:
        steps.append(f"treble=g={track['treble_db']}")
    if track["room"]:
        wet = track["room"]
        steps.append(f"aecho=1:0.9:23|41|67|97:{wet * .35:.3f}|{wet * .27:.3f}|{wet * .2:.3f}|{wet * .13:.3f}")
    if track["gain_db"]:
        steps.append(f"volume={track['gain_db']}dB")
    if track["pan"]:
        left, right = min(1.0, 1 - track["pan"]), min(1.0, 1 + track["pan"])
        steps.append(f"pan=stereo|c0={left:.3f}*c0|c1={right:.3f}*c1")
    if track["fade_in_s"]:
        steps.append(f"afade=t=in:d={min(track['fade_in_s'], out)}")
    if track["fade_out_s"]:
        fade = min(track["fade_out_s"], out)
        steps.append(f"afade=t=out:st={out - fade}:d={fade}")
    if track["start_s"]:
        steps.append(f"adelay={int(track['start_s'] * 1000)}:all=1")
    return ",".join(steps), track["start_s"] + out


def loudness(path: Path) -> tuple[float | None, float | None]:
    """(loudness in LUFS, highest peak in dB); None for silence."""
    told = _run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-af", "ebur128=peak=true", "-f", "null", "-"])
    text = told.stderr.decode(errors="replace").rpartition("Summary:")[2]
    level = re.search(r"I:\s+(-?[\d.]+) LUFS", text)
    peak = re.search(r"Peak:\s+(-?[\d.]+) dBFS", text)
    value = float(level[1]) if level else None
    return value if value is not None and value > -60 else None, float(peak[1]) if peak else None


def mix(data: dict[str, Any]) -> tuple[bytes, dict[str, Any]]:
    """The finished file and what it is: ``mime``, ``duration_s``, ``lufs``, ``peak_db``."""
    kind = str(data.get("format") or "wav").lower()
    if kind not in FORMATS:
        raise EditError(f"format must be one of {', '.join(FORMATS)}")
    wanted = data.get("tracks")
    if not isinstance(wanted, list) or not 1 <= len(wanted) <= MAX_TRACKS:
        raise EditError(f"tracks must be a list of 1 to {MAX_TRACKS}")
    target: float | None = None
    if data.get("lufs") is not False:
        try:
            target = float(data["lufs"]) if data.get("lufs") is not None else TARGET_LUFS
        except (TypeError, ValueError):
            raise EditError("lufs must be a number, or false to leave the level alone") from None
        if not -40 <= target <= -6:
            raise EditError("lufs must be within -40..-6")
    tracks = [read_track(raw, number) for number, raw in enumerate(wanted, 1)]
    if sum(len(track["sound"]) for track in tracks) > MAX_BYTES:
        raise EditError(f"the files may have at most {MAX_BYTES >> 20} MB together")
    mime, codec = FORMATS[kind]
    with tempfile.TemporaryDirectory(prefix="mix-") as folder:
        inputs: list[str] = []
        graph: list[str] = []
        ends = []
        for number, track in enumerate(tracks):
            path = Path(folder) / f"in{number}"
            path.write_bytes(track.pop("sound"))
            filters, end = track_filters(track, seconds_of(path))
            inputs += ["-i", str(path)]
            graph.append(f"[{number}:a:0]{filters}[t{number}]")
            ends.append(end)
        if max(ends) > MAX_SECONDS:
            raise EditError(f"a mix may last {MAX_SECONDS / 3600:g} hours")
        graph.append("".join(f"[t{number}]" for number in range(len(tracks)))
                     + f"amix=inputs={len(tracks)}:duration=longest:normalize=0[mix]")
        plain, done = Path(folder) / "plain.wav", Path(folder) / f"done.{kind}"
        _run(["ffmpeg", "-v", "error", "-y", *inputs, "-filter_complex", ";".join(graph), "-map", "[mix]",
              "-ar", str(RATE), "-c:a", "pcm_f32le", str(plain)])
        level, _peak = loudness(plain)
        gain = target - level if target is not None and level is not None else 0.0
        # Rare peaks are held under the top instead of making the whole mix softer; they are found between samples too.
        master = f"volume={gain:.2f}dB,aresample={RATE * 4},alimiter=limit=0.84:level=false:attack=2:release=60,aresample={RATE}"
        _run(["ffmpeg", "-v", "error", "-y", "-i", str(plain), "-af", master, "-ar", str(RATE), *codec, str(done)])
        level, peak = loudness(done)
        return done.read_bytes(), {"mime": mime, "format": kind, "duration_s": round(seconds_of(done), 2),
                                   "tracks": len(tracks), "lufs": level, "peak_db": peak}
