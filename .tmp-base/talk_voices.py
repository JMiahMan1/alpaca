"""Conversations with voices that sound like people: Breeze TTS 2, on every card at once.

Kokoro (audio_server.py) answers in the time of a breath and stays Jarvis' voice.
For a podcast nobody waits for the first word, so a far larger model may speak:
it laughs, sighs and takes a tone, and a voice is made from a description.

``python3 talk_voices.py <order.json> <folder>`` is a process of its own: ended
or stopped, it leaves nothing on the cards. An order is::

    {"speakers": {"Ann": {"how": "A warm woman in her thirties ..."}},
     "lines": [{"speaker": "Ann", "text": "(laugh) Good morning.", "how": "amused"}]}

A speaker may bring ``ref`` (a file in the folder) and ``ref_text`` instead of a
description. A described voice is spoken once as a sample and then copied from that
sample, so it is the same person in every line. Each finished line is a file;
an order that was interrupted goes on where it stopped.

The planner of the sentence (backbone) lives on the card with the most memory, the text
reader and the fine sound (depth decoder) on the next one: each frame passes through both.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger("talk_voices")

ENGINE_DIR = os.getenv("TALK_ENGINE_DIR", "/opt/breeze-tts")
PACKAGES_DIR = os.getenv("TALK_PACKAGES_DIR", "/opt/breeze-packages")
MODEL_DIR = os.getenv("TALK_MODEL_DIR", "/cache/huggingface/breeze-tts-2")
MODEL_ID = os.getenv("TALK_MODEL_ID", "BreezeBlue/Breeze-TTS-2")
MODEL_NAME = "breeze-tts-2"
#: What a described voice says once. Its sound is the reference for all lines, so it is calm and has every kind of sound.
SAMPLE_TEXT = ("I grew up in a quiet town, and most evenings we sat outside and talked until it got dark. "
               "Nobody was in a hurry. I still think about those long summer nights, and the people who were there.")
MAX_LINES, MAX_CHARS = 200, 900
#: How strongly the description is followed (the maker's advice); a plain copy of a voice needs none.
FOLLOW = 4.0
#: How strongly a line follows its own direction: more, and the voice drifts away from the person.
LEAN = 1.5
#: 12.5 frames are one second. Longer than any line of MAX_CHARS, short enough to end a voice that never stops.
MAX_FRAMES = 1500


def check(order: dict[str, Any]) -> dict[str, Any]:
    """The order as the engine needs it, or ValueError with what is wrong, for a person."""
    speakers, lines = order.get("speakers"), order.get("lines")
    if not isinstance(speakers, dict) or not speakers:
        raise ValueError("speakers: name each voice, with a description in 'how'")
    if not isinstance(lines, list) or not 1 <= len(lines) <= MAX_LINES:
        raise ValueError(f"lines: between 1 and {MAX_LINES} are needed")
    voices: dict[str, dict[str, Any]] = {}
    for name, voice in speakers.items():
        voice = voice if isinstance(voice, dict) else {}
        how, ref, ref_text = (str(voice.get(key) or "").strip() for key in ("how", "ref", "ref_text"))
        if bool(ref) != bool(ref_text):
            raise ValueError(f"{name}: a recording needs its exact words in 'ref_text', and the words need the recording")
        if not how and not ref:
            raise ValueError(f"{name}: describe the voice in 'how'")
        voices[str(name)] = {"how": how, "ref": ref, "ref_text": ref_text, "seed": int(voice.get("seed") or 7)}
    spoken = []
    for number, line in enumerate(lines, 1):
        line = line if isinstance(line, dict) else {}
        speaker, text = str(line.get("speaker") or ""), str(line.get("text") or "").strip()
        if speaker not in voices:
            raise ValueError(f"line {number}: there is no speaker '{speaker}'")
        if not text:
            raise ValueError(f"line {number}: nothing to say")
        if len(text) > MAX_CHARS:
            raise ValueError(f"line {number}: {len(text)} characters, at most {MAX_CHARS}")
        spoken.append({"speaker": speaker, "text": text, "how": str(line.get("how") or "").strip(),
                       "seed": int(line.get("seed") or voices[speaker]["seed"]),
                       "follow": min(FOLLOW, max(1.0, float(line.get("follow") or LEAN)))})
    return {"speakers": voices, "lines": spoken}


def folder_name(order: dict[str, Any]) -> str:
    """The same order finds its finished lines again, any change gets a folder of its own."""
    return hashlib.sha256(json.dumps(order, sort_keys=True).encode()).hexdigest()[:20]


def places(memory: list[int]) -> tuple[int, int]:
    """(card of the planner, card of everything else): the largest card and the next one, or one card twice."""
    order = sorted(range(len(memory)), key=lambda card: memory[card], reverse=True)
    return order[0], order[1] if len(order) > 1 else order[0]


def moved(value: Any, device: str) -> Any:
    """``value`` with every tensor in it on ``device``."""
    if hasattr(value, "to") and hasattr(value, "device"):
        return value.to(device)
    if type(value) in (list, tuple):
        return type(value)(moved(one, device) for one in value)
    if hasattr(value, "keys"):
        for key in list(value.keys()):
            value[key] = moved(value[key], device)
    return value


def own_copies(leaving: list[Any], staying: list[Any]) -> int:
    """Parts of the model share tables. One that leaves for another card gets its own copy of
    what it shares, or it takes the table along from the part that stays. How many were copied."""
    kept = {id(table) for part in staying for table in part.parameters()}
    copied = 0
    for part in leaving:
        for module in part.modules():
            for name, table in list(module.named_parameters(recurse=False)):
                if id(table) in kept:
                    setattr(module, name, type(table)(table.data.clone(), requires_grad=False))
                    copied += 1
    return copied


#: How loud speech is in the finished conversation, and the breath between two people and within one's own lines.
SPEECH_DB, TURN_S, BREATH_S = -20.0, 0.32, 0.22


#: Music under words: how long it is heard alone first, how soft it is then, and how soft it is at the end of a show.
ALONE_S, UNDER, ENDING = 6.0, .16, .41


def _even(sound: Any, rate: int, who: str) -> tuple[Any, int, int]:
    """(as loud as everybody else, first sample that is heard, last one) of [frame] or [frame, channel]."""
    import numpy as np

    window = max(1, rate // 50)
    power = np.square(sound if sound.ndim == 1 else sound.mean(axis=1))
    level = np.sqrt(np.convolve(power, np.ones(window) / window, "same"))
    top = float(level.max(initial=0.0))
    if top <= 0:
        raise RuntimeError(f"{who} stayed silent")
    said = np.nonzero(level > max(10 ** (-50 / 20), top * 10 ** (-45 / 20)))[0]
    loud = float(np.sqrt(np.mean(np.square(level[level > top * .1]))))
    sound = sound * min(10 ** (SPEECH_DB / 20) / loud, .89 / float(np.abs(sound).max()))
    return (sound, max(0, said[0] - window), said[-1] + 2 * window) if len(said) else (sound, 0, len(sound))


def _faded(sound: Any, rate: int, rise_s: float, fall_s: float) -> Any:
    import numpy as np

    rise, fall = min(int(rise_s * rate), len(sound) // 2), min(int(fall_s * rate), len(sound) // 2)
    sound[:rise] *= np.sin(np.linspace(0, np.pi / 2, rise, dtype=np.float32))[:, None]
    sound[len(sound) - fall:] *= np.cos(np.linspace(0, np.pi / 2, fall, dtype=np.float32))[:, None]
    return sound


def joined(lines: list[Any], rate: int) -> tuple[Any, list[dict[str, Any]]]:
    """One conversation as [frame, 2], and when each line is said.

    A line is (speaker, samples), or ``{"music", "samples", "under"}`` for a piece of music: between two lines, or
    ``under`` the words: it opens a show alone and goes on softly while somebody speaks, or begins under the last words.
    Silence around a line goes, everybody is equally loud, and people sit a little apart.
    """
    import numpy as np

    people = list(dict.fromkeys(line[0] for line in lines if not isinstance(line, dict)))
    parts, times, at, before = [], [], 0, None
    for number, line in enumerate(lines):
        if isinstance(line, dict):
            samples = np.asarray(line["samples"], dtype=np.float32)
            sound, first, last = _even(np.repeat(samples, 2, axis=1) if samples.shape[1] == 1 else samples, rate, line["music"])
            sound = np.array(sound[first:last])
            if line.get("under") and any(not isinstance(one, dict) for one in lines[number + 1:]):
                alone, turn = min(int(ALONE_S * rate), len(sound) // 2), int(1.5 * rate)
                softer = np.full(len(sound), UNDER, dtype=np.float32)
                softer[:alone] = 1
                softer[alone:alone + turn] = np.linspace(1, UNDER, turn, dtype=np.float32)[:len(sound) - alone]
                start = at
                parts.append((start, _faded(sound * softer[:, None], rate, .3, 3)))
                at = start + alone + rate
            elif line.get("under"):
                start = max(0, at - 2 * rate)
                parts.append((start, _faded(sound * ENDING, rate, 1.5, 4)))
                at = max(at, start + len(sound))
            else:
                start = at + (int(.35 * rate) if at else 0)
                parts.append((start, _faded(sound, rate, .35, 1.2)))
                at = start + len(sound) + int(.15 * rate)
            times.append({"music": line["music"], "start_s": round(start / rate, 2), "end_s": round((start + len(sound)) / rate, 2)})
            before = None
            continue
        speaker, samples = line
        sound, first, last = _even(np.asarray(samples, dtype=np.float32).reshape(-1), rate, speaker)
        sound = sound[first:last]
        edge = min(rate // 100, len(sound) // 2)
        sound[:edge] *= np.linspace(0, 1, edge, dtype=np.float32)
        sound[len(sound) - edge:] *= np.linspace(1, 0, edge, dtype=np.float32)
        if before is not None:
            at += int(rate * (TURN_S if speaker != before else BREATH_S))
        aside = 0.0 if len(people) < 2 else 2 * people.index(speaker) / (len(people) - 1) - 1
        parts.append((at, np.stack([sound * (1 - .1 * max(0, aside)), sound * (1 - .1 * max(0, -aside))], 1)))
        times.append({"speaker": speaker, "start_s": round(at / rate, 2), "end_s": round((at + len(sound)) / rate, 2)})
        at, before = at + len(sound), speaker
    out = np.zeros((max(start + len(sound) for start, sound in parts), 2), dtype=np.float32)
    for start, sound in parts:
        out[start:start + len(sound)] += sound
    return out, times


class Voices:
    """The loaded model. Only this class knows the engine."""

    def __init__(self) -> None:
        sys.path[:0] = [PACKAGES_DIR, ENGINE_DIR]
        import torch

        count = torch.cuda.device_count()
        if not count:
            raise RuntimeError("no graphics card is there for the voices")
        planner, rest = places([torch.cuda.get_device_properties(card).total_memory for card in range(count)])
        self.home, self.other = f"cuda:{planner}", f"cuda:{rest}"
        self.cards = [torch.cuda.get_device_name(card) for card in dict.fromkeys((planner, rest))]
        self._load(torch)

    def _load(self, torch: Any) -> None:
        import models.fast_streaming as engine
        from breeze_infer.runtime import update_generation_config_for_breeze
        from models.breeze import BreezeForConditionalGeneration
        from qwen_tts import Qwen3TTSTokenizer
        from transformers import AutoTokenizer

        path = MODEL_DIR
        if not (Path(path) / "config.json").is_file():
            from huggingface_hub import snapshot_download

            path = snapshot_download(MODEL_ID)
        home, other = self.home, self.other
        self.words = AutoTokenizer.from_pretrained(path, fix_mistral_regex=False)
        model = BreezeForConditionalGeneration.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="eager").eval()
        update_generation_config_for_breeze(model)
        away = ("text_encoder", "embed_text_tokens", "depth_decoder")
        own_copies([part for name, part in model.named_children() if name in away],
                   [part for name, part in model.named_children() if name not in away])
        for name, part in model.named_children():
            part.to(other if name in away else home)
            if name in ("text_encoder", "embed_text_tokens"):
                part.register_forward_pre_hook(
                    lambda _, args, named: (moved(args, other), {key: moved(one, other) for key, one in named.items()}),
                    with_kwargs=True)
                part.register_forward_hook(lambda _, args, out: moved(out, home))

        class DepthOnItsCard(engine.DepthDecoderGraph):  # type: ignore[misc, name-defined]
            def __init__(self, *args: Any, **named: Any) -> None:
                super().__init__(*args, **{**named, "device": other})

            def run(self, hidden: Any, first: Any, *args: Any, **named: Any) -> Any:
                return super().run(hidden.to(other), first.to(other), *args, **named).to(home)

        engine.DepthDecoderGraph = DepthOnItsCard
        # The engine asks the model where it is and expects one answer: the planner's card.
        engine._get_device = lambda _: torch.device(home)
        type(model).device = property(lambda _: torch.device(home))
        self.model, self.sound = model, Qwen3TTSTokenizer.from_pretrained(str(Path(path) / "audio_tokenizer"), device_map=home)
        self.runtime = engine.FastBreezeStreamingRuntime(
            model, self.sound,
            engine.FastStreamingConfig(
                max_new_tokens=MAX_FRAMES, max_seq_len=2048, fast_all=None, fast_text_encoder=False, fast_backbone_prefill=False,
                fast_backbone_decode=False, fast_depth_decoder=False, fast_codec=False, repetition_penalty=1.1),
            tokenizer=self.words)

    def say(self, text: str, out: Path, *, how: str = "", ref: Path | None = None, ref_text: str = "", seed: int = 7,
            follow: float = FOLLOW) -> float:
        """Speak ``text`` into the file ``out``; its length in seconds."""
        import numpy as np
        import soundfile
        from breeze_infer.runtime import set_all_seeds
        from breeze_infer.templates import get_template, prepare_inputs, select_template_name

        wish: dict[str, Any] = {"id": "line", "text": text, "speaker": "S0"}
        if how:
            wish["instruction"] = how
        if ref is not None:
            wish |= {"ref_audio_path": str(ref), "ref_text": ref_text}
        set_all_seeds(seed)
        ready = prepare_inputs(self.words, self.sound, self.model, [wish], get_template(select_template_name(wish)),
                               guidance_scale=follow if how else 1.0, guidance_scale_ref=None, guidance_scale_ins=None)
        pieces = [np.asarray(piece.audio).reshape(-1) for piece in self.runtime.iter_audio_chunks(ready, request_id="line", seed=seed)]
        if not pieces:
            raise RuntimeError("the voice stayed silent")
        samples, rate = np.concatenate(pieces), self.runtime.sample_rate
        part = out.with_suffix(".part.wav")
        soundfile.write(part, samples, rate, subtype="PCM_16")
        part.replace(out)
        return len(samples) / rate


def speak(order: dict[str, Any], folder: Path, voices: Any = None) -> dict[str, Any]:
    """Every line of a checked ``order`` as ``<number>.wav`` in ``folder``. Lines that are there are kept."""
    folder.mkdir(parents=True, exist_ok=True)
    todo = [number for number in range(len(order["lines"])) if not (folder / f"{number:03d}.wav").is_file()]
    started = time.monotonic()
    details: dict[str, Any] = {"engine": MODEL_NAME, "lines": len(order["lines"]), "spoken_now": len(todo)}
    if todo:
        voices = voices or Voices()
        details["cards"] = voices.cards
        refs: dict[str, tuple[Path, str]] = {}
        for index, (name, voice) in enumerate(order["speakers"].items()):
            if voice["ref"]:
                refs[name] = (folder / voice["ref"], voice["ref_text"])
                continue
            sample = folder / f"voice-{index}.wav"
            if not sample.is_file():
                voices.say(SAMPLE_TEXT, sample, how=voice["how"], seed=voice["seed"])
            refs[name] = (sample, SAMPLE_TEXT)
        for number in todo:
            line = order["lines"][number]
            ref, ref_text = refs[line["speaker"]]
            voices.say(line["text"], folder / f"{number:03d}.wav", how=line["how"], ref=ref, ref_text=ref_text, seed=line["seed"],
                       follow=line["follow"])
            logger.info("line %d of %d", number + 1, len(order["lines"]))
    return {**details, "took_s": round(time.monotonic() - started, 1)}


def main(order: str, folder: str) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    print(json.dumps(speak(check(json.loads(Path(order).read_text(encoding="utf-8"))), Path(folder))))


if __name__ == "__main__":
    main(*sys.argv[1:3])
