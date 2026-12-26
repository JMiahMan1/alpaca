"""Chords, melody and words of a finished song, as a chord sheet and as sheet music.

Everything is heard in the recording: beats and bars, the key, a chord for each
place it changes, the sung notes, and when each given word is sung. Nothing is
taken from how the song was asked for. The report says how well the written notes
fit the recording, next to what chance alone would give, so a bad result shows.

``python3 music_sheets.py <folder>`` reads ``order.json`` (title, lyrics, bpm)
with ``song.wav`` and ``voice.wav`` (that part of it, from music_parts.py) and writes
``song.musicxml``, ``song.mid``, ``song.chordpro``, ``sheet.html``, ``chords.html``,
``song.json`` and ``report.json``. It needs only the processor.

``song.json`` holds everything that stands on the pages. ``edited`` changes it (title, tempo,
key, chords, notes, words) and ``write`` makes all files from it again, without the recording.
"""

from __future__ import annotations

import base64
import html
import itertools
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

FILES = ("song.musicxml", "song.mid", "song.chordpro", "sheet.html", "chords.html", "song.json")
RATE, HOP = 22050, 256
STEP = HOP / RATE
SHARPS = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
FLATS = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")
#: Tones over the root and how loud each one is in a chord as played.
KINDS: dict[str, tuple[tuple[int, ...], tuple[float, ...], str]] = {
    "": ((0, 4, 7), (1, .8, 1), "major"),
    "m": ((0, 3, 7), (1, .8, 1), "minor"),
    "7": ((0, 4, 7, 10), (1, .8, .9, .6), "dominant"),
    "maj7": ((0, 4, 7, 11), (1, .8, .9, .6), "major-seventh"),
    "m7": ((0, 3, 7, 10), (1, .8, .9, .6), "minor-seventh"),
    "sus2": ((0, 2, 7), (1, .8, 1), "suspended-second"),
    "sus4": ((0, 5, 7), (1, .8, 1), "suspended-fourth"),
}
#: Chords that are never heard by themselves, only written by a person: tones over the root and the name in MusicXML.
WRITTEN = {**{kind: (tones, name) for kind, (tones, _, name) in KINDS.items()},
           "dim": ((0, 3, 6), "diminished"), "aug": ((0, 4, 8), "augmented"), "6": ((0, 4, 7, 9), "major-sixth"),
           "m6": ((0, 3, 7, 9), "minor-sixth"), "9": ((0, 2, 4, 7, 10), "dominant-ninth"), "dim7": ((0, 3, 6, 9), "diminished-seventh")}
#: Other ways people write the same chord.
SAME = {"maj": "", "M": "", "min": "m", "-": "m", "M7": "maj7", "min7": "m7", "-7": "m7", "sus": "sus4", "2": "sus2", "4": "sus4", "+": "aug", "o": "dim", "o7": "dim7"}
#: Krumhansl and Kessler's profiles: how strongly each step of the scale is felt in a key.
MAJOR = (6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88)
MINOR = (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17)
#: Fingers for the chords every guitar player knows; all others are the E or A shape moved up the neck.
SHAPES = {"C": "x32010", "D": "xx0232", "E": "022100", "F": "133211", "G": "320003", "A": "x02220", "B": "x24442",
          "Am": "x02210", "Bm": "x24432", "Dm": "xx0231", "Em": "022000", "Fm": "133111", "C7": "x32310", "D7": "xx0212",
          "E7": "020100", "G7": "320001", "A7": "x02020", "B7": "x21202", "Cmaj7": "x32000", "Dmaj7": "xx0222",
          "Fmaj7": "xx3210", "Gmaj7": "320002", "Amaj7": "x02120", "Am7": "x02010", "Dm7": "xx0211", "Em7": "022030",
          "Dsus2": "xx0230", "Dsus4": "xx0233", "Asus2": "x02200", "Asus4": "x02230", "Esus4": "022200", "Gsus4": "330013"}
E_SHAPE = {"": (0, 2, 2, 1, 0, 0), "m": (0, 2, 2, 0, 0, 0), "7": (0, 2, 0, 1, 0, 0), "m7": (0, 2, 0, 0, 0, 0),
           "maj7": (0, None, 1, 1, 0, None), "sus4": (0, 2, 2, 2, 0, 0)}
A_SHAPE = {"sus2": (None, 0, 2, 2, 0, 0), "dim": (None, 0, 1, 2, 1, None), "aug": (None, 0, 3, 2, 2, None), "6": (None, 0, 2, 2, 2, 2),
           "m6": (None, 0, 2, 2, 1, 2), "9": (None, 0, -1, 0, 0, 0), "dim7": (None, 0, 1, 2, 1, 2)}


# --- what is heard ------------------------------------------------------------


def key_of(chroma: Any) -> tuple[int, bool]:
    """(tonic, minor?) whose profile fits the sound of the whole song best."""
    import numpy as np

    fits = [(float(np.corrcoef(np.roll(profile, tonic), chroma)[0, 1]), tonic, minor)
            for minor, profile in ((False, MAJOR), (True, MINOR)) for tonic in range(12)]
    return max(fits)[1:]


def fifths_of(tonic: int, minor: bool) -> int:
    """Sharps (positive) or flats (negative) in the key signature."""
    count = ((tonic + 3 * minor) % 12 * 7) % 12
    return count - 12 if count > 6 else count


def scale_of(tonic: int, minor: bool) -> set[int]:
    start = (tonic + 3 * minor) % 12
    return {(start + step) % 12 for step in (0, 2, 4, 5, 7, 9, 11)}


def bars_of(change: Any, size: int) -> tuple[list[int], float]:
    """The beats that begin a bar of ``size`` beats, and how clearly: bars begin where the harmony
    changes. A singer who waits a beat, or comes in early, gives one longer or shorter bar."""
    import numpy as np

    change = (np.asarray(change) - np.mean(change)) / (np.std(change) + 1e-9)
    odd = 6.0
    best = np.zeros(size + 1)
    best[size] = -1e9
    steps = []
    for value in change:
        came, now = np.zeros(size + 1, int), np.full(size + 1, -1e9)
        begins = [(best[size - 1], size - 1), (best[size], size)] + ([(best[size - 2] - odd, size - 2)] if size > 3 else [])
        now[0], came[0] = max(begins)
        now[0] += value
        for place in range(1, size):
            now[place], came[place] = best[place - 1], place - 1
        now[size], came[size] = best[size - 1] - odd, size - 1
        steps.append(came)
        best = now
    place, firsts = int(best.argmax()), []
    clear = float(best.max()) / max(1, len(change) / size)
    for beat in range(len(steps) - 1, -1, -1):
        if place == 0:
            firsts.append(beat)
        place = int(steps[beat][place])
    return firsts[::-1], clear


def silent(chroma: Any, bass: Any, quiet: Any) -> None:
    """A beat in which nothing plays has no chord of its own: it gets the one that follows, at the end the last one."""
    for beats in (range(len(quiet) - 2, -1, -1), range(1, len(quiet))):
        for beat in beats:
            other = beat + 1 if beats.step < 0 else beat - 1
            if quiet[beat] and not quiet[other]:
                chroma[beat], bass[beat], quiet[beat] = chroma[other], bass[other], False


def chords_of(chroma: Any, bass: Any, firsts: set[int], scale: set[int]) -> list[tuple[int, str]]:
    """(root, kind) for every beat: what sounds best without changing more often than music does."""
    import numpy as np

    names, table, prior = [], [], []
    for root in range(12):
        for kind, (steps, loud, _) in KINDS.items():
            tones = np.zeros(12)
            tones[[(root + step) % 12 for step in steps]] = loud
            strange = len({(root + step) % 12 for step in steps} - scale)
            names.append((root, kind))
            table.append(tones / np.linalg.norm(tones))
            prior.append(-.12 * min(strange, 2) - (.05 if kind not in ("", "m") else 0))
    chroma = chroma / (np.linalg.norm(chroma, axis=1, keepdims=True) + 1e-9)
    bass = bass / (bass.sum(1, keepdims=True) + 1e-9)
    score = chroma @ np.array(table).T + .55 * bass[:, [root for root, _ in names]] + np.array(prior)
    best, steps = score[0].copy(), []
    for beat in range(1, len(score)):
        cost = .15 if beat in firsts else .4
        other = int(best.argmax())
        steps.append(np.where(best >= best[other] - cost, np.arange(len(names)), other))
        best = np.maximum(best, best[other] - cost) + score[beat]
    path = [int(best.argmax())]
    for came in reversed(steps):
        path.append(int(came[path[-1]]))
    return [names[state] for state in reversed(path)]


def _pitch_piece(job: tuple[str, int, int]) -> Any:
    import librosa
    import numpy as np

    path, start, end = job
    lead = min(start, HOP * 40)
    sound, _ = librosa.load(path, sr=RATE, mono=True, offset=(start - lead) / RATE, duration=(end - start + lead + HOP * 40) / RATE)
    pitch, _, _ = librosa.pyin(sound, fmin=70, fmax=1000, sr=RATE, frame_length=2048, hop_length=HOP, fill_na=np.nan)
    return pitch[lead // HOP:lead // HOP + (end - start) // HOP]


def pitch_of(path: str, length: int) -> Any:
    """The sung pitch as a (broken) MIDI note number for every step, nan where nobody sings."""
    import numpy as np

    size = HOP * 1720  # twenty seconds
    jobs = [(path, start, min(length, start + size)) for start in range(0, length, size)]
    with ProcessPoolExecutor(max(1, min(6, (os.cpu_count() or 2) - 2))) as pool:
        heard = np.concatenate(list(pool.map(_pitch_piece, jobs)))
    return 69 + 12 * np.log2(heard / 440)


def lines_of(lyrics: str) -> list[tuple[str, str]]:
    """(section, line) of every sung line. A line in square brackets names the section that follows."""
    section, found = "", []
    for raw in (lyrics or "").splitlines():
        line = raw.strip()
        if re.fullmatch(r"\[[^\]]+\]", line):
            section = line[1:-1].split("-")[0].strip()
        elif line:
            found.append((section, line))
    return found


def words_of(path: str, lines: list[tuple[str, str]]) -> list[dict[str, Any]]:
    """When every given word is sung (forced alignment of English speech)."""
    import numpy as np
    import soundfile
    import torch
    import torchaudio

    sound, rate = soundfile.read(path, dtype="float32", always_2d=True)
    voice = torchaudio.functional.resample(torch.from_numpy(sound.mean(1))[None], rate, 16000)
    bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
    model, codes = bundle.get_model().eval(), {letter: at for at, letter in enumerate(bundle.get_labels())}
    pieces, hop, lead, length = [], 16000 * 16, 16000 * 2, voice.shape[1]
    with torch.inference_mode():
        for start in range(0, length, hop):
            first, last = max(0, start - lead), min(length, start + hop + lead)
            if last - first < 800:
                break
            heard = model(voice[:, first:last])[0][0].log_softmax(-1)
            skip = round((start - first) / 320)
            pieces.append(heard[skip:skip + round((min(length, start + hop) - start) / 320)])
    chances = torch.cat(pieces)[None]
    flat = []
    for number, (_, line) in enumerate(lines):
        for word in line.split():
            letters = re.sub(r"[^A-Z']", "", word.upper())
            if letters.strip("'"):
                flat.append((number, word, letters))
    tokens = [codes[letter] for *_, letters in flat for letter in "|" + letters]
    if not tokens or len(tokens) * 1.2 > chances.shape[1]:
        return []
    path_, score = torchaudio.functional.forced_align(chances, torch.tensor([tokens], dtype=torch.int32), blank=0)
    spans, at, found = torchaudio.functional.merge_tokens(path_[0], score[0].exp()), 0, []
    for number, word, letters in flat:
        mine = spans[at + 1:at + 1 + len(letters)]
        at += 1 + len(letters)
        found.append({"line": number, "word": word, "start": mine[0].start * .02, "end": mine[-1].end * .02,
                      "sure": float(np.mean([span.score for span in mine]))})
    return found


def nearer(words: list[dict[str, Any]]) -> None:
    """A word that could not be made out may end up far behind its line, in the noise at the end of the song.
    A singer does not wait that long inside a line: it begins where the word before it ends."""
    for number, word in enumerate(words[1:], 1):
        before = words[number - 1]
        if word["line"] == before["line"] and word["start"] - before["end"] > 3 and word["sure"] < .5:
            word["start"], word["end"] = before["end"] + .06, before["end"] + .4


def held(pitch: Any, heard: Any, start: float, end: float, limit: float) -> list[list[float]]:
    """[from, to, note] of what is sung from ``start``: to ``end``, and on while the voice does not pause, up to ``limit``."""
    import numpy as np
    from scipy.ndimage import median_filter

    first, last = max(0, int(start / STEP)), min(len(pitch), int(limit / STEP))
    here, sung = pitch[first:last], heard[first:last]
    stop, quiet = len(here), 0
    for at in range(max(1, int((end - start) / STEP)), len(here)):
        quiet = 0 if sung[at] else quiet + 1
        if quiet > .2 / STEP:
            stop = at - quiet
            break
    here, sung = here[:stop], sung[:stop]
    places = np.nonzero(sung)[0]
    if len(places) < 4:
        return []
    smooth = median_filter(np.interp(np.arange(len(here)), places, here[places]), size=max(3, int(.12 / STEP) | 1))
    notes = np.round(smooth).astype(int)
    parts: list[list[int]] = []
    for at, note in enumerate(notes):
        if parts and parts[-1][2] == note:
            parts[-1][1] = at + 1
        else:
            parts.append([at, at + 1, int(note)])
    while len(parts) > 1:  # short steps in between are slides, not notes
        short = min(range(len(parts)), key=lambda at: parts[at][1] - parts[at][0])
        if (parts[short][1] - parts[short][0]) * STEP >= .17:
            break
        beside = [at for at in (short - 1, short + 1) if 0 <= at < len(parts)]
        into = min(beside, key=lambda at: abs(parts[at][2] - parts[short][2]))
        parts[into][0], parts[into][1] = min(parts[into][0], parts[short][0]), max(parts[into][1], parts[short][1])
        parts.pop(short)
        parts = [part for at, part in enumerate(parts) if not (at and parts[at - 1][2] == part[2] and _grow(parts[at - 1], part))]
    return [[first * STEP + a * STEP, first * STEP + b * STEP, note] for a, b, note in parts]


def _grow(into: list[int], part: list[int]) -> bool:
    into[1] = part[1]
    return True


def same_octave(notes: list[dict[str, Any]]) -> None:
    """A pitch tracker now and then hears an overtone, or the octave below. Voices rarely leap further than a
    sixth, so of each note heard and its octaves the ones are kept that make the calmest line."""
    shifts, best, steps = (-12, 0, 12), [0.0, 0.0, 0.0], []
    for at, note in enumerate(notes):
        long = min(2.0, .5 + (note["b"] - note["a"]) / 4)  # a long note is heard better than a short one
        own = [0.0 if not shift else 3.0 * long for shift in shifts]
        if not at:
            best = own
            continue
        before = notes[at - 1]
        rest = 1.0 if note["a"] - before["b"] < 4 else .5
        leaps = [[best[old] + rest * max(0, abs(note["pitch"] + shift - before["pitch"] - shifts[old]) - 5) for old in range(3)] for shift in shifts]
        steps.append([min(range(3), key=row.__getitem__) for row in leaps])
        best = [min(row) + cost for row, cost in zip(leaps, own, strict=False)]
    if not notes:
        return
    path = [min(range(3), key=best.__getitem__)]
    for came in reversed(steps):
        path.append(came[path[-1]])
    for note, choice in zip(notes, reversed(path), strict=False):
        note["pitch"] += shifts[choice]


# --- what is written ----------------------------------------------------------


def syllables(word: str) -> list[str]:
    import pyphen

    return pyphen.Pyphen(lang="en_US").inserted(word, "\u0000").split("\u0000") if len(word) > 3 else [word]


def on_the_grid(words: list[dict[str, Any]], place: Any, scale: set[int], end: int) -> list[dict[str, Any]]:
    """The sung words as notes on sixteenths of the bar, one after the other, each syllable on a note of its own."""
    notes: list[dict[str, Any]] = []
    for word in words:
        parts = [[place(a), place(b), int(note)] for a, b, note in word["notes"]]
        for part in parts:
            if part[2] % 12 not in scale:  # a slide or a blue note is written as the step it leans on
                part[2] += -1 if (part[2] - 1) % 12 in scale else 1
        merged: list[list[Any]] = []
        for part in parts:
            if merged and (merged[-1][2] == part[2] or part[1] - part[0] < 1.3):
                merged[-1][1] = part[1]
            else:
                merged.append(part)
        texts = syllables(word["word"])
        while len(merged) < len(texts):
            longest = max(range(len(merged)), key=lambda at: merged[at][1] - merged[at][0])
            a, b, note = merged[longest]
            b = max(b, a + 2)
            merged[longest:longest + 1] = [[a, (a + b) / 2, note], [(a + b) / 2, b, note]]
        for at, (a, b, note) in enumerate(merged):
            text = texts[at] if at < len(texts) else None
            whole = "single" if len(texts) == 1 else "begin" if at == 0 else "end" if at == len(texts) - 1 else "middle"
            notes.append({"a": a, "b": b, "pitch": note, "text": text, "syllable": whole, "line": word["line"], "at": word["notes"][min(at, len(word["notes"]) - 1)][0], "word": word.get("id")})
    same_octave(notes)
    before = -1
    for note in notes:  # eighths where they fit, sixteenths where the singer needs them
        start = 2 * round(note["a"] / 2)
        start = start if start > before else round(note["a"])
        before = note["start"] = max(start, before + 1)
    for note, after in zip(notes, [*notes[1:], None], strict=False):
        stop, following = max(note["start"] + 1, 2 * round(note["b"] / 2)), after["start"] if after else end
        note["stop"] = following if following - stop <= 2 or stop > following else stop
    return [note for note in notes if note["start"] < end]


_LENGTHS = {16: ("whole", 0), 12: ("half", 1), 8: ("half", 0), 6: ("quarter", 1), 4: ("quarter", 0),
            3: ("eighth", 1), 2: ("eighth", 0), 1: ("16th", 0)}


def lengths(at: int, left: int) -> list[tuple[int, int]]:
    """``left`` sixteenths from ``at`` in the bar as (place, length) that a musician reads at a glance."""
    fits = {16: (0,), 12: (0, 4), 8: (0, 4, 8, 12, 16), 6: (0, 8), 4: (0, 2, 4, 6, 8, 10, 12, 14, 16)}
    out = []
    while left:
        size = next(size for size in _LENGTHS if size <= left and (
            at in fits[size] if size in fits else at % 4 == 0 if size == 3 else at % 2 == 0 if size == 2 else True))
        out.append((at, size))
        at, left = at + size, left - size
    return out


def _spelled(note: int, names: tuple[str, ...]) -> tuple[str, int]:
    name = names[note % 12]
    return name[0], {"#": 1, "b": -1}.get(name[1:], 0)


def musicxml(song: dict[str, Any], notes: list[dict[str, Any]]) -> str:
    names, starts = song["names"], song["starts"]
    out = []
    for bar, (first, last) in enumerate(itertools.pairwise(starts)):
        size, xml = (last - first) // 4, []
        if bar and bar in song["sections"]:
            xml.append('<print new-system="yes"/>')
        if not bar or size != (first - starts[bar - 1]) // 4:
            whole = "" if bar else f"<divisions>4</divisions><key><fifths>{song['fifths']}</fifths></key>"
            clef = "" if bar else f"<clef><sign>G</sign><line>2</line>{'<clef-octave-change>-1</clef-octave-change>' if song['low'] else ''}</clef>"
            xml.append(f"<attributes>{whole}<time><beats>{size}</beats><beat-type>4</beat-type></time>{clef}</attributes>")
        if bar in song["sections"]:
            xml.append(f'<direction placement="above"><direction-type><rehearsal>{html.escape(song["sections"][bar])}</rehearsal></direction-type></direction>')
        if not bar:
            xml.append(f'<direction placement="above"><direction-type><metronome><beat-unit>quarter</beat-unit><per-minute>{song["bpm"]}</per-minute>'
                       f'</metronome></direction-type><sound tempo="{song["bpm"]}"/></direction>')
        for beat, (root, kind) in song["changes"][bar]:
            step, alter = _spelled(root, names)
            offset = f"<offset>{beat * 4}</offset>" if beat else ""
            xml.append(f"<harmony><root><root-step>{step}</root-step>{f'<root-alter>{alter}</root-alter>' if alter else ''}</root>"
                       f'<kind text="{kind}">{WRITTEN[kind][1]}</kind>{offset}</harmony>')
        xml.extend(_bar_notes(notes, first, last, names))
        if bar == len(starts) - 2:
            xml.append('<barline location="right"><bar-style>light-heavy</bar-style></barline>')
        out.append(f'<measure number="{bar + 1}">{"".join(xml)}</measure>')
    return ('<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" '
            '"http://www.musicxml.org/dtds/partwise.dtd">\n<score-partwise version="4.0"><work><work-title>'
            f'{html.escape(song["title"])}</work-title></work><part-list><score-part id="P1"><part-name>Voice</part-name></score-part></part-list>'
            '<part id="P1">' + "\n".join(out) + "</part></score-partwise>")


def _bar_notes(notes: list[dict[str, Any]], first: int, last: int, names: tuple[str, ...]) -> list[str]:
    parts: list[tuple[int, int, dict[str, Any] | None, bool, bool]] = []
    now = first
    for note in notes:
        if note["stop"] <= first or note["start"] >= last:
            continue
        start, stop = max(first, note["start"]), min(last, note["stop"])
        parts += [(at, size, None, False, False) for at, size in lengths(now - first, start - now)]
        cut = lengths(start - first, stop - start)
        parts += [(at, size, note, n > 0 or note["start"] < first, n < len(cut) - 1 or note["stop"] > last) for n, (at, size) in enumerate(cut)]
        now = stop
    if now == first:
        return [f'<note><rest measure="yes"/><duration>{last - first}</duration></note>']
    parts += [(at, size, None, False, False) for at, size in lengths(now - first, last - now)]
    beams = _beams(parts)
    out = []
    for number, (_, size, note, tied, ties) in enumerate(parts):
        kind = f"<type>{_LENGTHS[size][0]}</type>{'<dot/>' * _LENGTHS[size][1]}"
        if note is None:
            out.append(f"<note><rest/><duration>{size}</duration>{kind}</note>")
            continue
        step, alter = _spelled(note["pitch"], names)
        tie = ('<tie type="stop"/>' if tied else "") + ('<tie type="start"/>' if ties else "")
        lyric = "" if tied or not note["text"] else (f"<lyric><syllabic>{note['syllable']}</syllabic><text>{html.escape(note['text'])}</text></lyric>")
        out.append(f"<note><pitch><step>{step}</step>{f'<alter>{alter}</alter>' if alter else ''}<octave>{note['pitch'] // 12 - 1}</octave></pitch>"
                   f"<duration>{size}</duration>{tie}{kind}{beams.get(number, '')}"
                   + (f"<notations>{tie.replace('<tie ', '<tied ')}</notations>" if tie else "") + f"{lyric}</note>")
    return out


def _beams(parts: list[Any]) -> dict[int, str]:
    groups: dict[int, list[int]] = {}
    for number, (at, size, note, *_) in enumerate(parts):
        if note is not None and size <= 3:
            groups.setdefault(at // 4, []).append(number)
    out = {}
    for group in groups.values():
        if len(group) < 2 or group[-1] - group[0] != len(group) - 1:
            continue
        for n, number in enumerate(group):
            text = f'<beam number="1">{"begin" if not n else "end" if n == len(group) - 1 else "continue"}</beam>'
            if parts[number][1] == 1:
                left = n > 0 and parts[group[n - 1]][1] == 1
                right = n < len(group) - 1 and parts[group[n + 1]][1] == 1
                text += '<beam number="2">' + ("continue" if left and right else "begin" if right else "end" if left
                                               else "forward hook" if n < len(group) - 1 else "backward hook") + "</beam>"
            out[number] = text
    return out


def shape_of(root: int, kind: str) -> str:
    """Six strings from low to high: a fret, or x for a string that is not played."""
    for names in (SHARPS, FLATS):
        if names[root] + kind in SHAPES:
            return SHAPES[names[root] + kind]
    if kind in A_SHAPE:  # its root is on the fifth string
        fret = (root - 9) % 12 or 12
        return "".join("x" if at is None else _fret(at + fret) for at in A_SHAPE[kind])
    fret = (root - 4) % 12 or 12
    return "".join("x" if at is None else _fret(at + fret) for at in E_SHAPE[kind])


def _fret(number: int) -> str:
    return "0123456789abcdefgh"[number]


def diagram(name: str, shape: str) -> str:
    frets = [None if one == "x" else int(one, 18) for one in shape]
    top = max(one for one in frets if one is not None)
    base = 0 if top <= 4 else min(one for one in frets if one) - 1
    out = [f'<svg viewBox="0 0 100 122" width="80" role="img" aria-label="{html.escape(name)}"><text x="50" y="15" text-anchor="middle" font-size="16" '
           f'font-weight="700">{html.escape(name)}</text><rect x="20" y="32" width="60" height="{1 if base else 3.5}"/>']
    out += [f'<line x1="20" x2="80" y1="{33 + n * 19}" y2="{33 + n * 19}" stroke="#111"/>' for n in range(1, 5)]
    if base:
        out.append(f'<text x="14" y="46" text-anchor="end" font-size="10">{base + 1}</text>')
    for string, fret in enumerate(frets):
        x = 20 + string * 12
        out.append(f'<line x1="{x}" x2="{x}" y1="33" y2="109" stroke="#111"/>')
        if fret is None or not fret:
            out.append(f'<text x="{x}" y="28" text-anchor="middle" font-size="10">{"x" if fret is None else "o"}</text>')
        else:
            out.append(f'<circle cx="{x}" cy="{33 + (fret - base) * 19 - 9.5}" r="5.6"/>')
    return "".join(out) + "</svg>"


def chord_sheets(song: dict[str, Any], words: list[dict[str, Any]], lines: list[tuple[str, str]]) -> tuple[str, str]:
    """(ChordPro, a page to print): each chord over the word where it begins; bars without singing as a row of chords."""
    changes = [(song["time"](bar, beat), name_of(song, chord)) for bar, found in enumerate(song["changes"]) for beat, chord in found]
    spans = [[min(one["start"] for one in mine), max(one["notes"][-1][1] if one["notes"] else one["end"] for one in mine)] if mine else None
             for mine in ([word for word in words if word["line"] == number] for number in range(len(lines)))]
    over: dict[tuple[int, int], list[str]] = {}
    after: dict[int, list[str]] = {}
    alone: dict[int, list[str]] = {}
    for at, name in changes:
        line = next((n for n, span in enumerate(spans) if span and span[0] - .9 <= at <= span[1]), None)
        before = next((n for n in range(len(spans) - 1, -1, -1) if spans[n] and spans[n][1] < at), None)
        if line is None and before is not None and before + 1 < len(lines) and lines[before + 1][0] == lines[before][0]:
            after.setdefault(before, []).append(name)  # a breath between two lines of a verse
            continue
        if line is None:
            alone.setdefault(next((n for n, span in enumerate(spans) if span and span[0] > at), len(lines)), []).append(name)
            continue
        mine = [word for word in words if word["line"] == line]
        near = min(range(len(mine)), key=lambda n: abs(mine[n]["start"] - at))
        if at > mine[-1]["end"] + .3:
            after.setdefault(line, []).append(name)
        else:
            over.setdefault((line, near), []).append(name)
    pro = [f"{{title: {song['title']}}}", f"{{key: {song['key']}}}", f"{{tempo: {song['bpm']}}}", f"{{time: {song['size']}/4}}", ""]
    page, section = [], None
    for number, (name, _) in enumerate([*lines, ("", "")]):
        if alone.get(number):
            label = "Intro" if not number else "Ending" if number == len(lines) else "Between"
            page.append(f"<section><h2>{label}</h2><p class=r>{html.escape('  '.join(alone[number]))}</p></section>")
            pro += [f"{{comment: {label}}}", " ".join(f"[{one}]" for one in alone[number]), ""]
        if number == len(lines):
            break
        if name != section or alone.get(number) or not page:
            section = name
            page.append(f"<section><h2>{html.escape(name)}</h2>" if name else "<section>")
            if name:
                pro.append(f"{{comment: {name}}}")
        else:
            page[-1] = page[-1].removesuffix("</section>")
        mine = [word for word in words if word["line"] == number]
        shown, text = "", ""
        for at, word in enumerate(mine):
            names = over.get((number, at), [])
            shown += f"<span class=w><b>{html.escape(' '.join(names)) or '&#8203;'}</b>{html.escape(word['word'])}</span> "
            text += "".join(f"[{one}]" for one in names) + word["word"] + " "
        if after.get(number):
            shown += f"<span class=w><b>{html.escape(' '.join(after[number]))}</b>&nbsp;</span>"
            text += " ".join(f"[{one}]" for one in after[number])
        page[-1] += f"<div class=l>{shown}</div></section>"
        pro.append(text.strip())
        if number + 1 == len(lines) or lines[number + 1][0] != name:
            pro.append("")
    used = list(dict.fromkeys(chord for found in song["changes"] for _, chord in found))
    shapes = "".join(diagram(name_of(song, chord), shape_of(*chord)) for chord in used[:12])
    return "\n".join(pro).strip() + "\n", (
        f"<!DOCTYPE html><html lang=en><meta charset=utf-8><title>{html.escape(song['title'])}</title><style>@page{{size:Letter;margin:.55in .6in}}"
        "body{font:10.4pt Georgia,serif;margin:0 auto;max-width:7.4in;color:#111;background:#fff}h1{font-size:26pt;margin:0;font-weight:400}h2{font:700 9.8pt Helvetica,Arial;margin:0 0 1pt;color:#7a3b10}"
        ".h p{margin:3pt 0 8pt;font-size:11pt}.d{display:flex;flex-wrap:wrap;gap:12pt;margin-bottom:12pt}.c{columns:2 3.2in;column-gap:.3in}section{break-inside:avoid;margin:0 0 9pt}"
        ".l{line-height:1.15;margin-bottom:3pt;padding-left:1em;text-indent:-1em}.w{display:inline-block;text-indent:0;vertical-align:bottom}.w b{display:block;font:700 10.5pt Helvetica,Arial;color:#0b4a8f;white-space:nowrap;min-height:1.15em}.w b:not(:empty){margin-right:.15em}"
        "@media screen{body{padding:16px}}.r{font:700 12pt/1.5 Helvetica,Arial;color:#0b4a8f;margin:3pt 0;word-spacing:6pt}</style>"
        f"<div class=h><h1>{html.escape(song['title'])}</h1><p>Key of {song['key']}, {song['size']}/4, {song['bpm']} beats a minute.</p><div class=d>{shapes}</div></div>"
        f"<div class=c>{''.join(page)}</div></html>")


def name_of(song: dict[str, Any], chord: tuple[int, str]) -> str:
    return song["names"][chord[0]] + chord[1]


def engraved(xml: str, song: dict[str, Any]) -> tuple[str, bytes]:
    """(the pages to print, the MIDI file) as Verovio sets them."""
    import verovio

    kit = verovio.toolkit()
    kit.setOptions({"pageWidth": 2159, "pageHeight": 2794, "scale": 42, "breaks": "smart", "footer": "none", "header": "none",
                    "pageMarginLeft": 130, "pageMarginRight": 130, "pageMarginTop": 110, "pageMarginBottom": 270, "spacingSystem": 9,
                    "lyricSize": 5.0, "svgViewBox": True, "justifyVertically": False})
    if not kit.loadData(xml):
        raise RuntimeError("the notes could not be engraved")
    count = kit.getPageCount()
    title = (f"<header><h1>{html.escape(song['title'])}</h1><p>Voice and chords, key of {song['key']}, {song['bpm']} beats a minute.</p></header>")
    pages = "".join(f"<div class=p>{title if not at else ''}{kit.renderToSVG(at + 1)}<footer>{at + 1} of {count}</footer></div>" for at in range(count))
    return (f"<!DOCTYPE html><html lang=en><meta charset=utf-8><title>{html.escape(song['title'])}</title><style>@page{{size:Letter;margin:0}}body{{margin:0;font-family:Georgia,serif;color:#111;background:#fff}}"
            ".p{width:8.5in;max-width:100vw;aspect-ratio:8.5/11;margin:0 auto;page-break-after:always;position:relative;overflow:hidden}.p:last-child{page-break-after:auto}.p>svg{position:absolute;inset:0;width:100%;height:100%}header+svg{top:7.5%!important}"
            "header{position:absolute;top:3%;width:100%;text-align:center}h1{font-size:26pt;font-weight:400;margin:0}header p{font-size:10.5pt;margin:4pt 0}footer{position:absolute;bottom:2.5%;width:100%;text-align:center;font-size:9pt}"
            f"@media screen and (max-width:700px){{h1{{font-size:5vw}}header p,footer{{font-size:2.4vw;margin:0}}}}</style>{pages}</html>", base64.b64decode(kit.renderToMIDI()))


# --- what a person changes ------------------------------------------------------


def chord_of(text: str) -> tuple[int, str]:
    found = re.fullmatch(r"([A-Ga-g])([#b]?)(.*)", text.strip())
    kind = SAME.get(found[3], found[3]) if found else ""
    if not found or kind not in WRITTEN:
        raise ValueError(f"'{text}' is not a chord that can be written here. A letter from A to G, # or b, and one of: {', '.join(one for one in WRITTEN if one)}")
    return ((SHARPS.index(found[1].upper()) + {"#": 1, "b": -1, "": 0}[found[2]]) % 12, kind)


def _bar(text: str, beats: int, before: list[list[Any]], names: tuple[str, ...]) -> list[list[Any]]:
    """The chords of a bar as [beat, root, kind]. Those that only got another name stay on their beat."""
    chords = [chord_of(one) for one in re.split(r"[\s|,]+", text.strip()) if one and one != "%"]
    if [names[root] + kind for _, root, kind in before] == text.split():
        return before
    if len(chords) > beats:
        raise ValueError(f"'{text}' has more chords than the bar has beats ({beats})")
    places = [beat for beat, _, _ in before] if len(before) == len(chords) else [-(-at * beats // len(chords)) for at in range(len(chords))]
    return [[place, root, kind] for place, (root, kind) in zip(places, chords, strict=True)]


def _notes_of(wanted: Any, score: dict[str, Any]) -> list[dict[str, Any]]:
    """The notes as a person left them: checked, in order, each syllable knowing its place in the word."""
    if not isinstance(wanted, list) or len(wanted) > 4000:
        raise ValueError("notes must be a list of {start, stop, pitch, text, word}")
    starts, notes = score["starts"], []
    for one in wanted:
        try:
            note = {"start": int(one["start"]), "stop": int(one["stop"]), "pitch": int(one["pitch"]), "text": str(one.get("text") or "").strip()[:60] or None,
                    "word": int(one["word"]) if one.get("word") is not None else None}
        except (TypeError, KeyError, ValueError, AttributeError) as error:
            raise ValueError("a note needs start, stop (sixteenths from the beginning) and pitch (middle C is 60)") from error
        if not 0 <= note["start"] < note["stop"] <= starts[-1]:
            raise ValueError("a note must begin and end inside the song")
        if not 24 <= note["pitch"] <= 108:
            raise ValueError("a note is higher or lower than anybody sings")
        notes.append(note)
    notes.sort(key=lambda note: note["start"])
    for note, after in itertools.pairwise(notes):
        if note["stop"] > after["start"]:
            bar = sum(start <= after["start"] for start in starts)
            raise ValueError(f"two notes are sung at the same time in bar {bar}")
    known = {word["id"]: word for word in score["words"]}
    fresh, line = max(known, default=-1) + 1, 0
    for note in notes:
        if note["word"] not in known and note["text"]:  # a new word, in the line of the one before it
            known[fresh] = {"id": fresh, "line": line, "word": "", "start": _second(score, note["start"]), "end": _second(score, note["stop"])}
            note["word"], fresh = fresh, fresh + 1
        line = note["line"] = known[note["word"]]["line"] if note["word"] in known else line
    for word in known.values():
        mine = [note for note in notes if note["word"] == word["id"]]
        spoken = [note for note in mine if note["text"]]
        if mine or any(note.get("word") == word["id"] for note in score["notes"]):
            word["word"] = "".join(note["text"] for note in spoken)
        if mine:
            word["end"] = _second(score, mine[-1]["stop"])
        for at, note in enumerate(spoken):
            note["syllable"] = "single" if len(spoken) == 1 else "begin" if not at else "end" if at == len(spoken) - 1 else "middle"
    for note in notes:
        note.setdefault("syllable", "single")
    score["words"] = sorted((word for word in known.values() if word["word"]), key=lambda word: (word["line"], word["start"]))
    return notes


def _second(score: dict[str, Any], place: float) -> float:
    """When a sixteenth is sung, in seconds from the beginning."""
    edges, beat = score["edges"], place / 4
    at = min(max(int(beat), 0), len(edges) - 2)
    return edges[at] + (min(beat, len(edges) - 1) - at) * (edges[at + 1] - edges[at])


def edited(score: dict[str, Any], changes: dict[str, Any]) -> dict[str, Any]:
    """The score with what a person changed: ``title``, ``bpm``, ``bars`` ({number: "Am G"}), ``sections`` ({number: name}),
    ``notes`` (all of them) and, last, ``transpose`` in half steps."""
    try:
        score = json.loads(json.dumps(score))
        bars, names = len(score["starts"]) - 1, tuple(score["names"])
        score["edges"][1], score["words"], score["notes"]
    except (KeyError, TypeError, IndexError) as error:
        raise ValueError("this is not a song.json of the music studio") from error
    if changes.get("title") is not None:
        score["title"] = str(changes["title"]).strip()[:120] or score["title"]
    if changes.get("bpm") is not None:
        if not 30 <= int(changes["bpm"]) <= 260:
            raise ValueError("bpm must be within 30..260")
        score["bpm"] = int(changes["bpm"])
    for kind in ("bars", "sections"):
        for number, text in (changes.get(kind) or {}).items():
            if not str(number).isdigit() or not 1 <= int(number) <= bars:
                raise ValueError(f"there is no bar {number}, the song has {bars}")
            at = int(number) - 1
            if kind == "bars":
                score["changes"][at] = _bar(str(text or ""), (score["starts"][at + 1] - score["starts"][at]) // 4, score["changes"][at], names)
            elif str(text or "").strip():
                score["sections"][str(at)] = str(text).strip()[:60]
            else:
                score["sections"].pop(str(at), None)
    if not score["changes"][0]:
        raise ValueError("the first bar needs a chord")
    if changes.get("notes") is not None:
        score["notes"] = _notes_of(changes["notes"], score)
    shift = int(changes.get("transpose") or 0)
    if not -12 <= shift <= 12:
        raise ValueError("transpose must be within -12..12 half steps")
    if shift:
        minor = score["key"].endswith("m")
        tonic = (names.index(score["key"].removesuffix("m")) + shift) % 12
        score["fifths"] = fifths_of(tonic, minor)
        score["names"] = FLATS if score["fifths"] < 0 else SHARPS
        score["key"] = score["names"][tonic] + ("m" if minor else "")
        score["changes"] = [[[beat, (root + shift) % 12, kind] for beat, root, kind in here] for here in score["changes"]]
        for note in score["notes"]:
            note["pitch"] += shift
        if any(not 24 <= note["pitch"] <= 108 for note in score["notes"]):
            raise ValueError("so far up or down nobody could sing it")
    pitches = sorted(note["pitch"] for note in score["notes"])
    score["low"] = bool(pitches) and pitches[len(pitches) // 2] < 58
    score["report"] = {**(score.get("report") or {}), **_told(score), "edited": True}
    return score


def _told(score: dict[str, Any]) -> dict[str, Any]:
    named = [[score["names"][root] + kind for _, root, kind in here] for here in score["changes"]]
    return {"title": score["title"], "key": score["key"], "bpm": score["bpm"], "beats_in_a_bar": score["size"], "bars": len(score["starts"]) - 1,
            "chords": list(dict.fromkeys(name for here in named for name in here)), "bars_as_written": " | ".join(" ".join(here) or "%" for here in named),
            "notes": len(score["notes"]), "words": sum(bool(word["word"]) for word in score["words"])}


def write(folder: Path, score: dict[str, Any]) -> None:
    """Every page and file of the score."""
    song = {**score, "names": tuple(score["names"]), "sections": {int(bar): name for bar, name in score["sections"].items()},
            "changes": [[(beat, (root, kind)) for beat, root, kind in here] for here in score["changes"]],
            "time": lambda bar, beat: _second(score, score["starts"][bar] + 4 * beat)}
    xml = musicxml(song, score["notes"])
    sheet, midi = engraved(xml, song)
    words = [{**word, "notes": []} for word in score["words"]]
    pro, page = chord_sheets(song, words if words and words[0]["word"] else [], [tuple(line) for line in score["lines"]] if words and words[0]["word"] else [])
    for name, text in (("song.musicxml", xml), ("song.chordpro", pro), ("sheet.html", sheet), ("chords.html", page), ("song.json", json.dumps(score)),
                       ("report.json", json.dumps(score["report"], indent=1))):
        (folder / name).write_text(text, encoding="utf-8")
    (folder / "song.mid").write_bytes(midi)


# --- the whole ----------------------------------------------------------------


def fit(song: dict[str, Any], notes: list[dict[str, Any]], pitch: Any, chroma: Any) -> dict[str, Any]:
    """How well what is written fits what is heard, and what the same notes fit elsewhere in the song (chance)."""
    import numpy as np

    def tune(shift: float) -> float | None:
        right = heard = 0
        for note in notes:
            here = pitch[int((song["second"](note["start"]) + shift) / STEP):int((song["second"](note["stop"]) + shift) / STEP)]
            here = here[~np.isnan(here)]
            right += int((np.abs((here - note["pitch"] + 6) % 12 - 6) < .6).sum())
            heard += len(here)
        return round(100 * right / heard) if heard else None

    def harmony(shift: int) -> int:
        good = 0
        for beat, (root, kind) in enumerate(song["chords"]):
            tones = [(root + step) % 12 for step in KINDS[kind][0][:3]]
            here = chroma[(beat + shift) % len(chroma)]
            good += here[tones].sum() >= .93 * max(here[[(r + s) % 12 for s in steps]].sum() for r in range(12) for steps in ((0, 4, 7), (0, 3, 7)))
        return round(100 * good / len(song["chords"]))

    return {"tune_on_pitch_percent": tune(0) if notes else None,
            "tune_by_chance_percent": round(float(np.mean([tune(s) or 0 for s in (3.3, 7.9, 13.4)]))) if notes else None,
            "beats_with_the_written_chord_percent": harmony(0),
            "beats_by_chance_percent": round(float(np.mean([harmony(s) for s in (7, 18, 29)])))}


def make(folder: Path, order: dict[str, Any]) -> dict[str, Any]:
    import librosa
    import numpy as np

    voice, _ = librosa.load(folder / "voice.wav", sr=RATE, mono=True)
    band, _ = librosa.load(folder / "song.wav", sr=RATE, mono=True)
    voice = librosa.util.fix_length(voice, size=len(band))
    band = band - voice  # what plays while the voice sings
    if len(band) < RATE * 8:
        raise ValueError("the song is shorter than eight seconds")
    if float(np.abs(band).max()) < 1e-3:
        raise ValueError("no instruments are heard, so there are no chords to write")
    wish = float(order.get("bpm") or 0)
    onset = librosa.onset.onset_strength(y=band, sr=RATE, hop_length=HOP)
    _, beats = librosa.beat.beat_track(onset_envelope=onset, sr=RATE, hop_length=HOP, start_bpm=wish or 95, tightness=100 if not wish else 300, units="time", trim=False)
    if len(beats) < 8:
        raise ValueError("no steady beat is heard in the song")
    gap = float(np.median(np.diff(beats)))
    beats = np.concatenate([np.arange(beats[0] - gap, 0, -gap)[::-1], beats])
    edges = np.append(beats, beats[-1] + gap)
    colour = librosa.feature.chroma_cqt(y=librosa.effects.harmonic(band), sr=RATE, hop_length=512, bins_per_octave=36)
    low = librosa.feature.chroma_cqt(y=band, sr=RATE, hop_length=512, fmin=librosa.note_to_hz("E1"), n_octaves=2, bins_per_octave=36)

    def by_beat(sound: Any) -> Any:
        cut = np.clip((edges * RATE / 512).astype(int), 0, sound.shape[1] - 1)
        return np.array([np.median(sound[:, a:max(a + 1, b)], axis=1) for a, b in itertools.pairwise(cut)])

    chroma, bass = by_beat(colour), by_beat(low)
    loudness = librosa.feature.rms(y=band, frame_length=1024, hop_length=512)
    level = by_beat(loudness)[:, 0]
    silent(chroma, bass, level < .05 * float(np.median(level)))
    tonic, minor = key_of(chroma.mean(0))
    scale, fifths = scale_of(tonic, minor), fifths_of(tonic, minor)
    names = FLATS if fifths < 0 else SHARPS
    whole = np.concatenate([chroma / (np.linalg.norm(chroma, axis=1, keepdims=True) + 1e-9), bass / (np.linalg.norm(bass, axis=1, keepdims=True) + 1e-9)], axis=1)
    change = np.append(0, 1 - (whole[1:] * whole[:-1]).sum(1) / 2)
    found = {size: bars_of(change, size) for size in (4, 3)}
    size = 3 if found[3][1] > 1.25 * found[4][1] else 4
    firsts = found[size][0]
    if not firsts:
        raise ValueError("no bars are heard in the song")
    if firsts[0]:  # the bar that had begun before the first beat
        missing = -firsts[0] % size
        edges = np.concatenate([edges[0] - gap * np.arange(missing, 0, -1), edges])
        chroma, bass = (np.concatenate([np.repeat(one[:1], missing, 0), one]) for one in (chroma, bass))
        firsts = [0] + [one + missing for one in firsts]
    # In a minor key the chord on the fifth step is usually major: its third is not in the signature.
    chords = chords_of(chroma, bass, set(firsts), scale | ({(tonic + 11) % 12} if minor else set()))
    ends = [*firsts, len(chords)]
    if ends[-1] - ends[-2] not in range(2, size + 2):
        ends.pop()
    starts = [4 * one for one in ends]
    bars = len(starts) - 1

    def second(place: float) -> float:
        return float(np.interp(place / 4, np.arange(len(edges)), edges))

    changes = [[(beat - first, chords[beat]) for beat in range(first, last) if beat == first or chords[beat] != chords[beat - 1]]
               for first, last in itertools.pairwise(ends)]
    changes = [[one for one in here if number == 0 or one[0] or one[1] != chords[ends[number] - 1]] for number, here in enumerate(changes)]
    song: dict[str, Any] = {
        "title": str(order.get("title") or "Song")[:120], "names": names, "fifths": fifths, "key": names[tonic] + ("m" if minor else ""),
        "bpm": round(60 / gap), "size": size, "starts": starts, "chords": chords, "changes": changes, "low": False, "sections": {},
        "second": second, "time": lambda bar, beat: second(starts[bar] + 4 * beat)}

    lines, words, notes, warnings = lines_of(str(order.get("lyrics") or "")), [], [], []
    loud = librosa.feature.rms(y=voice, frame_length=1024, hop_length=HOP)[0]
    sings = float(loud.max(initial=0)) > .01
    pitch = np.array([])
    if sings:
        pitch = pitch_of(str(folder / "voice.wav"), len(voice))
        loud = loud[:len(pitch)]
        heard = ~np.isnan(pitch[:len(loud)]) & (loud > np.percentile(loud[loud > 1e-3], 25) * .6)
        pitch = pitch[:len(loud)]
        if lines:
            words = words_of(str(folder / "voice.wav"), lines)
            nearer(words)
        if lines and not words:
            warnings.append("The lyrics are longer than the song, so the words were left out.")
        if words:
            for number, word in enumerate(words):
                limit = words[number + 1]["start"] - .04 if number + 1 < len(words) else len(pitch) * STEP
                word["notes"] = held(pitch, heard, word["start"] - .04, word["end"], min(limit, word["end"] + 4.5))
        else:  # no words are known: every stretch of singing
            places = np.nonzero(heard)[0]
            for part in np.split(places, np.nonzero(np.diff(places) > .15 / STEP)[0] + 1):
                if len(part) * STEP > .12:
                    a, b = part[0] * STEP, (part[-1] + 1) * STEP
                    words.append({"line": 0, "word": "", "start": a, "end": b, "sure": 1.0, "notes": held(pitch, heard, a, b, b)})
        for number, word in enumerate(words):
            word["id"] = number
            if not word["notes"]:  # breathed or spoken: on the note beside it
                near = next((words[at]["notes"][0][2] for by in range(1, len(words)) for at in (number + by, number - by)
                             if 0 <= at < len(words) and words[at]["notes"]), None)
                word["notes"] = [[word["start"], word["end"], near]] if near is not None else []
        grid = np.arange(len(edges)) * 4.0
        notes = on_the_grid([word for word in words if word["notes"]], lambda at: float(np.interp(at, edges, grid)), scale, starts[-1])
        if notes:
            song["low"] = float(np.median([note["pitch"] for note in notes])) < 58
        unsure = [word["word"] for word in words if word["sure"] < .3 and word["word"]]
        if len(unsure) > .25 * max(1, len(words)):
            warnings.append(f"{len(unsure)} of {len(words)} words could not be heard clearly, so they may stand in the wrong place. Check that the lyrics are what is sung.")
    else:
        warnings.append("No singing is heard: only the chords were written.")
    before = None
    for number, (name, _) in enumerate(lines if words and words[0]["word"] else []):
        first = next((note["start"] for note in notes if note["line"] == number), None)
        if name and first is not None and (name != before or (number and lines[number - 1][0] != name)):
            bar = max(0, int(np.searchsorted(starts, first + 6, "right")) - 1)
            song["sections"].setdefault(min(bar, bars - 1), name)
            before = name
    score: dict[str, Any] = {
        "title": song["title"], "names": list(names), "fifths": fifths, "key": song["key"], "bpm": song["bpm"], "size": size, "low": song["low"],
        "starts": [int(one) for one in starts], "edges": [round(float(one), 3) for one in edges], "sections": {str(bar): name for bar, name in song["sections"].items()},
        "changes": [[[int(beat), int(root), kind] for beat, (root, kind) in here] for here in changes], "lines": lines,
        "words": [{"id": word["id"], "line": word["line"], "word": word["word"], "start": round(float(word["start"]), 3),
                   "end": round(float(word["notes"][-1][1] if word["notes"] else word["end"]), 3)} for word in words],
        "notes": [{"start": int(note["start"]), "stop": int(note["stop"]), "pitch": int(note["pitch"]), "text": note["text"], "syllable": note["syllable"],
                   "line": note["line"], "word": note["word"]} for note in notes]}
    report = score["report"] = {**_told(score), **fit(song, notes, pitch, chroma), "warnings": warnings}
    write(folder, score)
    return report


if __name__ == "__main__":
    here = Path(sys.argv[1])
    print(json.dumps(make(here, json.loads((here / "order.json").read_text(encoding="utf-8")))))
