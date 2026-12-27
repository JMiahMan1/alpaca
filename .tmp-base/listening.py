"""What is heard in a recording, and which of several takes of a spoken line is the best.

A voice model says the same line a little differently each time: a word gets lost, the
voice drifts away from the person, a pause stands in an odd place. So a line is spoken
several times, and measured: the words that a listener (the household's speech
recognition) makes out, how near the voice is to the person's, how lively the melody is,
the longest pause and the pace. Numbers do not hear beauty, but they do find what is wrong.

``python3 listening.py <folder>`` reads ``takes.json`` there (``{"voices": {name: file},
"lines": [{"speaker", "text", "takes": [file, ...]}]}``) and prints what it chose.
It needs only the processor.
"""

from __future__ import annotations

import difflib
import json
import math
import os
import re
import socket
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import audio_edit

#: The speech recognition of this machine (Wyoming), on the processor. Empty: nothing is listened to.
LISTENER = os.getenv("LISTENER_ADDRESS", "whisper:10300")
HEARD_RATE, PIECE_S, LISTENER_TIMEOUT_S = 16000, 20.0, 90


_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
_TENS = ["twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def _said(number: int) -> list[str]:
    """A number as it is spoken; the listener writes 72 where the text says seventy-two."""
    if number < 20:
        return [_ONES[number]]
    if number < 100:
        return [_TENS[number // 10 - 2], *(_said(number % 10) if number % 10 else [])]
    for size, name in ((1_000_000, "million"), (1000, "thousand"), (100, "hundred")):
        if number >= size:
            return [*_said(number // size), name, *(_said(number % size) if number % size else [])]
    raise AssertionError(number)


def plain(text: str) -> list[str]:
    """The words that are spoken or sung: no (laugh), no [Verse 1], no punctuation, and numbers as words."""
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)
    text = re.sub(r"(\d{1,2}):00\b", r"\1", text)
    text = re.sub(r"\d{1,9}", lambda found: f" {' '.join(_said(int(found[0])))} ", text)
    text = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", text.lower().replace("\u2019", "'"))
    return [word for word in re.sub(r"[^\w']+", " ", text.replace("-", " ")).split() if word.strip("'")]


def compared(text: str, heard: str) -> dict[str, Any]:
    """How many of the words in ``text`` were heard in their order, and which were not."""
    wanted, got = plain(text), plain(heard)
    found = [False] * len(wanted)
    for block in difflib.SequenceMatcher(None, wanted, got, autojunk=False).get_matching_blocks():
        found[block.a:block.a + block.size] = [True] * block.size
    return {"words": len(wanted), "heard": sum(found), "more": len(got) - sum(found),
            "missing": [word for word, here in zip(wanted, found, strict=True) if not here][:40]}


def _transcript(pcm: bytes) -> str:
    host, _, port = LISTENER.rpartition(":")
    with socket.create_connection((host, int(port)), timeout=LISTENER_TIMEOUT_S) as line:

        def send(kind: str, data: dict[str, Any] | None = None, payload: bytes = b"") -> None:
            head = {"type": kind, "data": data or {}, **({"payload_length": len(payload)} if payload else {})}
            line.sendall(json.dumps(head).encode() + b"\n" + payload)

        form = {"rate": HEARD_RATE, "width": 2, "channels": 1}
        send("transcribe")
        send("audio-start", form)
        for at in range(0, len(pcm), 32000):
            send("audio-chunk", form, pcm[at:at + 32000])
        send("audio-stop")
        with line.makefile("rb") as answer:
            while True:
                raw = answer.readline()
                if not raw:
                    raise OSError("the speech recognition hung up")
                head = json.loads(raw)
                data = head.get("data") or {}
                if head.get("data_length"):
                    data |= json.loads(answer.read(head["data_length"]))
                if head.get("payload_length"):
                    answer.read(head["payload_length"])
                if head["type"] == "transcript":
                    return str(data.get("text") or "").strip()


def hear(sound: bytes) -> str:
    """Everything that is said or sung, in pieces that the speech recognition can hold."""
    import numpy as np

    samples, _ = audio_edit.samples_of_bytes(sound, HEARD_RATE)
    pcm = (np.clip(samples.mean(axis=1), -1, 1) * 32767).astype("<i2")
    step = int(PIECE_S * HEARD_RATE)
    return " ".join(_transcript(pcm[at:at + step].tobytes()) for at in range(0, len(pcm), step) if len(pcm) - at > HEARD_RATE // 4 or not at)


def alive(path: str) -> dict[str, Any]:
    """Length, middle pitch, how far the melody moves (half steps) and the longest pause."""
    import librosa
    import numpy as np

    sound, rate = librosa.load(path, sr=HEARD_RATE)
    sound, _ = librosa.effects.trim(sound, top_db=40)
    pitch, _, _ = librosa.pyin(sound, fmin=65, fmax=420, sr=rate, frame_length=1024, hop_length=256)
    pitch = pitch[~np.isnan(pitch)]
    level = librosa.amplitude_to_db(librosa.feature.rms(y=sound, frame_length=1024, hop_length=256)[0] + 1e-6)
    longest = run = 0
    for quiet in level < level.max() - 32:
        run = run + 1 if quiet else 0
        longest = max(longest, run)
    hz = float(np.median(pitch)) if len(pitch) else None
    steps = 12 * np.log2(pitch / hz) if hz else np.zeros(1)
    return {"seconds": len(sound) / rate, "hz": hz, "moves": float(np.percentile(steps, 90) - np.percentile(steps, 10)), "pause": longest * 256 / rate}


def _person(path: str) -> Any:
    """The colour of a voice, or None when the recording is too short to tell."""
    import librosa

    import voice_clone

    sound, _ = librosa.load(path, sr=voice_clone.SR)
    size, step = voice_clone.SR * 6, voice_clone.SR * 4
    try:
        return voice_clone._embed([sound[at:at + size] for at in range(0, max(1, len(sound) - voice_clone.SR * 2), step)]).flatten()
    except ValueError:
        return None


def fault(words: dict[str, Any] | None, sound: dict[str, Any], same: float | None, own_hz: float | None) -> float:
    """What is wrong with a take, 0 for nothing. Wrong words weigh most, then another voice, then a dull or halting delivery."""
    total = 0.0
    if words:
        total += 60 * (1 - 2 * words["heard"] / max(1, words["words"] + words["heard"] + words["more"]))
        pace = words["words"] / max(.1, sound["seconds"])
        total += 4 * max(0, pace - 3.6) + 4 * max(0, 1.7 - pace)
    if same is not None:
        total += 12 * max(0, .9 - same)
    if sound["hz"] and own_hz:
        total += max(0, abs(12 * math.log2(sound["hz"] / own_hz)) - 1)
    return total + 3 * max(0, sound["pause"] - .9) + .25 * max(0, 8 - sound["moves"])


def choose(order: dict[str, Any], folder: Path) -> dict[str, Any]:
    """For each line the number of its best take and what was heard in it."""
    several = [line for line in order["lines"] if len(line["takes"]) > 1]
    voices = {line["speaker"]: str(folder / order["voices"][line["speaker"]]) for line in several if line["speaker"] in order["voices"]}
    files = [str(folder / take) for line in several for take in line["takes"]]
    sounds: dict[str, dict[str, Any]] = {}
    people: dict[str, Any] = {}
    if files:
        with ProcessPoolExecutor(max_workers=max(1, min(6, (os.cpu_count() or 2) // 2))) as pool:
            sounds = dict(zip([*files, *voices.values()], pool.map(alive, [*files, *voices.values()]), strict=True))
        people = {file: _person(file) for file in [*files, *voices.values()]}
    deaf = "" if LISTENER else "no speech recognition is set up (LISTENER_ADDRESS)"
    chosen = []
    for line in order["lines"]:
        found = []
        for number, take in enumerate(line["takes"]):
            file, words = str(folder / take), None
            if not deaf:
                try:
                    words = compared(line["text"], hear(Path(file).read_bytes()))
                except (OSError, ValueError) as error:
                    deaf = str(error)
            if file not in sounds:
                found.append((0.0, number, words, None))
                continue
            own, same = voices.get(line["speaker"]), None
            if own and people[file] is not None and people[own] is not None:
                import torch

                same = float(torch.cosine_similarity(people[file], people[own], dim=0))
            found.append((fault(words, sounds[file], same, sounds[own]["hz"] if own else None), number, words, same))
        _, number, words, same = min(found, key=lambda one: one[:2])
        chosen.append({"take": number, "takes": len(found), **({key: words[key] for key in ("words", "heard", "missing")} if words else {}),
                       **({"likeness": round(same, 2)} if same is not None else {})})
    return {"lines": chosen, "warnings": [f"The words could not be checked: {deaf}."] if deaf else []}


if __name__ == "__main__":
    here = Path(sys.argv[1])
    print(json.dumps(choose(json.loads((here / "takes.json").read_text(encoding="utf-8")), here)))
