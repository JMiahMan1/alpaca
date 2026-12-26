"""Chords and notes heard in a song (music_sheets.py), without the big listening programs."""

import re
import xml.etree.ElementTree as ET

import numpy as np
import pytest

import music_sheets as sheets


def _sound_of(chords):
    """(chroma, bass) of one beat per chord, as an instrument would play it."""
    chroma, bass = np.full((len(chords), 12), .05), np.full((len(chords), 12), .02)
    for beat, (root, kind) in enumerate(chords):
        for step, loud in zip(sheets.KINDS[kind][0], (1, .8, 1, .7), strict=False):
            chroma[beat, (root + step) % 12] = loud
        bass[beat, root] = 1
    return chroma, bass


@pytest.mark.parametrize("tonic,minor,fifths", [(7, False, 1), (9, True, 0), (10, False, -2), (4, True, 1), (0, True, -3)])
def test_the_key_and_its_signature_are_heard(tonic, minor, fifths):
    chroma = np.roll(sheets.MINOR if minor else sheets.MAJOR, tonic)
    assert sheets.key_of(chroma) == (tonic, minor)
    assert sheets.fifths_of(tonic, minor) == fifths
    assert len(sheets.scale_of(tonic, minor)) == 7 and tonic in sheets.scale_of(tonic, minor)


def test_bars_begin_where_the_harmony_changes_also_after_a_short_bar():
    change = np.zeros(47)
    begins = [2, 6, 10, 14, 18, 21, 25, 29, 33, 37, 41, 45]  # the fifth bar has three beats
    change[begins] = 1
    assert sheets.bars_of(change, 4)[0] == begins
    waltz = np.zeros(48)
    waltz[::3] = 1
    assert sheets.bars_of(waltz, 3)[1] > 1.25 * sheets.bars_of(waltz, 4)[1]


def test_chords_are_heard_and_do_not_flicker():
    song = [(9, "m")] * 4 + [(4, "")] * 4 + [(9, "m")] * 4 + [(2, "m")] * 4 + [(7, "7")] * 4
    chroma, bass = _sound_of(song)
    chroma[6, 9] = .3  # a passing note is no chord of its own
    assert sheets.chords_of(chroma, bass, set(range(0, 20, 4)), sheets.scale_of(9, True)) == song


def test_silence_before_and_after_the_song_has_no_chord_of_its_own():
    chroma, bass = _sound_of([(3, "")] + [(9, "m")] * 3 + [(4, "")] + [(6, "")] * 2)
    sheets.silent(chroma, bass, np.array([True, False, False, False, False, True, True]))
    scale = sheets.scale_of(9, True) | {8}
    assert sheets.chords_of(chroma, bass, set(), scale) == [(9, "m")] * 4 + [(4, "")] * 3


def test_every_length_is_written_with_notes_that_add_up():
    for at in range(16):
        for left in range(1, 17 - at):
            parts = sheets.lengths(at, left)
            assert sum(size for _, size in parts) == left and parts[0][0] == at


def test_an_overtone_goes_back_to_its_octave_and_a_real_leap_stays():
    def line(*pitches):
        notes = [{"a": 4 * at, "b": 4 * at + 4, "pitch": pitch} for at, pitch in enumerate(pitches)]
        sheets.same_octave(notes)
        return [note["pitch"] for note in notes]

    assert line(62, 74, 64, 52, 65) == [62, 62, 64, 64, 65]
    assert line(60, 62, 64, 72, 72, 71, 72) == [60, 62, 64, 72, 72, 71, 72]
    assert line() == []


def test_a_word_lost_in_the_end_noise_comes_back_to_its_line():
    words = [{"line": 0, "start": 1, "end": 1.5, "sure": .9}, {"line": 0, "start": 30, "end": 30.4, "sure": .1},
             {"line": 1, "start": 40, "end": 41, "sure": .1}]
    sheets.nearer(words)
    assert words[1]["start"] == pytest.approx(1.56) and words[2]["start"] == 40


def _song(**more):
    changes = [[(0, (7, ""))], [(0, (2, "")), (2, (4, "m"))], [], [(0, (6, "m7"))]]
    return {"title": "Tea & <cake>", "names": sheets.SHARPS, "fifths": 1, "key": "G", "bpm": 90, "size": 4, "low": False,
            "starts": [0, 16, 32, 44, 60], "changes": changes, "sections": {0: "Verse"}, "time": lambda bar, beat: bar * 4 + beat, **more}


def _note(start, stop, pitch, text=None, syllable="single", line=0):
    return {"start": start, "stop": stop, "pitch": pitch, "text": text, "syllable": syllable, "line": line}


def test_every_bar_of_the_sheet_is_full_and_long_notes_are_tied_over():
    xml = ET.fromstring(sheets.musicxml(_song(), [_note(2, 5, 67, "Tea"), _note(5, 6, 66, "for", "begin"), _note(14, 21, 69, "two", "end")]))
    bars = xml.findall("part/measure")
    assert [sum(int(one.text) for one in bar.findall("note/duration")) for bar in bars] == [16, 16, 12, 16]
    assert [one.text for one in xml.iter("text")] == ["Tea", "for", "two"], "a tied note is sung once"
    assert len(xml.findall(".//tie[@type='start']")) == len(xml.findall(".//tie[@type='stop']")) >= 1
    assert xml.find("work/work-title").text == "Tea & <cake>"
    assert [one.text for one in bars[2].findall("attributes/time/beats")] == ["3"]
    assert bars[3].find("harmony/kind").text == "minor-seventh" and bars[3].find("harmony/root/root-alter").text == "1"


def test_the_chord_sheet_puts_each_chord_over_its_word_and_breaks_no_verse():
    lines = [("Verse", "Tea for two"), ("Verse", "And two for tea"), ("Chorus", "Home")]
    words = []
    for number, (_, line) in enumerate(lines):
        for at, word in enumerate(line.split()):
            begin = [4, 9, 20][number] + at
            words.append({"line": number, "word": word, "start": begin, "end": begin + .8, "notes": [[begin, begin + .8, 67]]})
    song = _song(changes=[[(0, (0, ""))], [(0, (7, ""))], [(0, (4, "m"))], [(0, (2, ""))], [(0, (9, "m"))], [(0, (0, ""))]],
                 time=lambda bar, beat: [0, 5, 7.9, 10, 16, 20][bar])
    pro, page = sheets.chord_sheets(song, words, lines)
    body = pro.split("\n\n", 1)[1]
    assert body == ("{comment: Intro}\n[C]\n\n{comment: Verse}\nTea [G]for two [Em]\nAnd [D]two for tea\n\n"
                    "{comment: Between}\n[Am]\n\n{comment: Chorus}\n[C]Home\n")
    assert "Tea &amp; &lt;cake&gt;" in page and page.count("<svg") == 5


def test_every_chord_has_a_shape_that_sounds_its_tones():
    strings = (4, 9, 2, 7, 11, 4)
    for root in range(12):
        for kind, (steps, _, _) in sheets.KINDS.items():
            shape = sheets.shape_of(root, kind)
            heard = {(strings[at] + int(one, 18)) % 12 for at, one in enumerate(shape) if one != "x"}
            tones = {(root + step) % 12 for step in steps}
            assert len(shape) == 6 and heard <= tones and len(heard) >= 3, (sheets.SHARPS[root] + kind, shape)
            assert re.fullmatch(r"[0-9a-hx]{6}", shape) and "<circle" in sheets.diagram("X", shape)
