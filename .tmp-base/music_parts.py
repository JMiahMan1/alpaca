"""One part out of a finished song: the voice, the drums, the bass, a guitar, or everything but the voice.

The song engine can be asked to "extract" a track, but what came back was the
whole song again (measured Dec 2026: an intro without singing stayed as loud as
before). Demucs is made for this. A song is cut into pieces that overlap, every
card takes the next piece as soon as it is free, and the pieces are faded into
each other, so all cards work on the same song together.

``python3 music_parts.py <song> <part> <out.wav>`` does it in a process of its
own: ended or stopped, it leaves nothing on the cards.
"""

from __future__ import annotations

import json
import logging
import queue
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

logger = logging.getLogger("music_parts")

#: part -> (the model that is best at it, its name there). "instruments" is the song without its voices.
PARTS = {
    "vocals": ("htdemucs_ft", "vocals"),
    "instruments": ("htdemucs_ft", "vocals"),
    "drums": ("htdemucs_ft", "drums"),
    "bass": ("htdemucs_ft", "bass"),
    "guitar": ("htdemucs_6s", "guitar"),
    "keyboard": ("htdemucs_6s", "piano"),
}
RATE = 44100
PIECE_S = 24.0
#: Heard by the model on both sides of a piece, and where two pieces are faded into each other.
MARGIN_S = 2.0


def pieces(length: int, rate: int = RATE) -> list[tuple[int, int]]:
    """(start, end) of overlapping pieces that cover ``length`` samples."""
    step, margin = int(PIECE_S * rate), int(MARGIN_S * rate)
    starts = range(0, max(length - margin, 1), step)
    return [(max(0, start - margin), min(length, start + step + margin)) for start in starts]


def joined(parts: list[tuple[int, Any]], length: int, rate: int = RATE):
    """The pieces [(start, samples as [channel, frame])] as one, each faded in where the one before it ends."""
    import numpy as np

    out = np.zeros((parts[0][1].shape[0], length), dtype=np.float32)
    covered = 0
    for start, sound in sorted(parts, key=lambda part: part[0]):
        end = start + sound.shape[1]
        over = max(0, covered - start)
        if over:
            fade = np.linspace(0.0, 1.0, over, dtype=np.float32)
            out[:, start:covered] = out[:, start:covered] * (1.0 - fade) + sound[:, :over] * fade
        out[:, start + over:end] = sound[:, over:]
        covered = end
    return out


def on_every_card(work: list, devices: list[str], run: Callable[[str, Any], Any], spare: str = "cpu") -> tuple[list, list[str]]:
    """``run(device, item)`` for all of ``work``, each device taking the next item when it is free.

    A card without room leaves its item to the others; only when no card has
    room is the work done on ``spare``. Returns the results in order, and who did them.
    """
    todo: queue.SimpleQueue = queue.SimpleQueue()
    for item in enumerate(work):
        todo.put(item)
    results: dict[int, Any] = {}
    used: list[str] = []
    errors: list[BaseException] = []

    def worker(device: str) -> None:
        while not errors:
            try:
                number, item = todo.get_nowait()
            except queue.Empty:
                return
            try:
                results[number] = run(device, item)
            except Exception as error:
                # Every kind of "out of memory" ends up here.
                if device != spare and "out of memory" in str(error).lower():
                    logger.warning("no room on %s for separating, the others go on", device)
                    todo.put((number, item))
                    return
                errors.append(error)
                return
            if device not in used:
                used.append(device)

    threads = [threading.Thread(target=worker, args=(device,)) for device in devices]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for device in (*used[:1], spare):
        if not errors and len(results) < len(work):
            worker(device)
    if errors:
        raise errors[0]
    return [results[number] for number in range(len(work))], used


def separate(samples, rate: int, part: str):
    """(samples as [frame, channel], rate, details): ``part`` of the song, as loud as it is in the song."""
    import julius
    import numpy as np
    import torch
    from demucs.apply import BagOfModels, apply_model
    from demucs.pretrained import get_model

    name, source = PARTS[part]
    model = get_model(name)
    if isinstance(model, BagOfModels):
        # In the tuned set each model is the expert for one part: only that one is needed.
        expert = next((i for i, weights in enumerate(model.weights) if weights[model.sources.index(source)] and sum(map(bool, weights)) == 1), None)
        model = model.models[0 if expert is None else expert]
    which = model.sources.index(source)
    sound = torch.from_numpy(np.array(samples, dtype=np.float32).T)
    if sound.shape[0] == 1:
        sound = sound.repeat(2, 1)
    sound = julius.resample_frac(sound[:2], rate, RATE)
    middle, spread = sound.mean(), sound.std().clamp_min(1e-6)
    ready = (sound - middle) / spread
    copies: dict[str, Any] = {}

    def run(device: str, span: tuple[int, int]):
        import copy

        if device not in copies:
            copies[device] = copy.deepcopy(model).to(device).eval()
        with torch.no_grad():
            found = apply_model(copies[device], ready[None, :, span[0]:span[1]], device=device, shifts=0, split=True, overlap=0.25)
        return (span[0], (found[0, which] * spread).cpu().numpy())

    devices = [f"cuda:{number}" for number in range(torch.cuda.device_count())]
    try:
        found, used = on_every_card(pieces(ready.shape[1]), devices, run)
    finally:
        copies.clear()
        if devices:
            torch.cuda.empty_cache()
    out = joined(found, ready.shape[1])
    if part == "instruments":
        out = sound.numpy() - out
    cards = [torch.cuda.get_device_name(int(one.split(":")[1])) if one != "cpu" else "the processor" for one in sorted(used)]
    return out.T, RATE, {"engine": "demucs", "synth_model": name, "cards": cards}


def main(song: str, part: str, out: str) -> None:
    import soundfile

    import audio_edit

    samples, rate = audio_edit.samples_of_bytes(Path(song).read_bytes())
    found, rate, details = separate(samples, rate, part)
    soundfile.write(out, found, rate, subtype="PCM_16")
    print(json.dumps(details))


if __name__ == "__main__":
    main(*sys.argv[1:4])
