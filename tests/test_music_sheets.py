"""Chords and notes heard in a song (music_sheets.py), without the big listening programs."""

import json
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
        for kind, (steps, _) in sheets.WRITTEN.items():
            shape = sheets.shape_of(root, kind)
            heard = {(strings[at] + int(one, 18)) % 12 for at, one in enumerate(shape) if one != "x"}
            tones = {(root + step) % 12 for step in steps}
            assert len(shape) == 6 and heard <= tones and len(heard) >= 3, (sheets.SHARPS[root] + kind, shape)
            assert re.fullmatch(r"[0-9a-hx]{6}", shape) and "<circle" in sheets.diagram("X", shape)


# --- changed by a person ---


def _score():
    lines = [["Verse", "Tea for two"], ["Chorus", "Coming home"]]
    words = [{"id": at, "line": line, "word": word, "start": start, "end": start + .8}
             for at, (line, word, start) in enumerate([(0, "Tea", 0), (0, "for", 1), (0, "two", 2), (1, "Coming", 4), (1, "home", 6)])]
    notes = [{**_note(0, 4, 67, "Tea"), "word": 0}, {**_note(4, 8, 66, "for"), "word": 1}, {**_note(8, 16, 69, "two"), "word": 2},
             {**_note(16, 20, 67, "Com", "begin", 1), "word": 3}, {**_note(20, 24, 69, "ing", "end", 1), "word": 3}, {**_note(24, 32, 71, "home", line=1), "word": 4}]
    return {"title": "Tea", "names": list(sheets.SHARPS), "fifths": 1, "key": "G", "bpm": 60, "size": 4, "low": False, "starts": [0, 16, 32], "edges": [float(one) for one in range(9)],
            "sections": {"0": "Verse", "1": "Chorus"}, "changes": [[[0, 7, ""], [2, 0, ""]], []], "lines": lines, "words": words, "notes": notes, "report": {"key": "G", "tune_on_pitch_percent": 80}}


def test_chords_title_and_words_are_changed_and_everything_else_stays(tmp_path, monkeypatch):
    before = _score()
    score = sheets.edited(before, {"title": "Coming Home", "bars": {"1": "Em C", "2": "D7/ G".replace("/", "")}, "sections": {"2": "Refrain"}})
    assert before == _score(), "what was given is not touched"
    assert score["changes"] == [[[0, 4, "m"], [2, 0, ""]], [[0, 2, "7"], [2, 7, ""]]]
    assert score["sections"] == {"0": "Verse", "1": "Refrain"} and score["notes"] == before["notes"]
    assert score["report"]["chords"] == ["Em", "C", "D7", "G"] and score["report"]["edited"] and score["report"]["tune_on_pitch_percent"] == 80
    monkeypatch.setattr(sheets, "engraved", lambda xml, song: (f"<p>{song['title']}</p>{xml}", b"MThd"))
    sheets.write(tmp_path, score)
    assert {one.name for one in tmp_path.iterdir()} == {*sheets.FILES, "report.json"}
    pro = (tmp_path / "song.chordpro").read_text()
    assert "{title: Coming Home}" in pro and "[Em]Tea" in pro and "[D7]Coming" in pro and "[G]home" in pro
    assert sheets.edited(json.loads((tmp_path / "song.json").read_text()), {})["changes"] == score["changes"], "it can be changed again"


def test_another_key_moves_chords_and_notes_and_is_spelled_as_players_expect():
    score = sheets.edited(_score(), {"transpose": 3})
    assert score["key"] == "Bb" and score["fifths"] == -2 and score["report"]["bars_as_written"] == "Bb Eb | %"
    assert [note["pitch"] for note in score["notes"][:2]] == [70, 69]
    assert sheets.edited(score, {"transpose": -3})["report"]["bars_as_written"] == "G C | %"


def test_notes_and_their_words_are_changed():
    notes = _score()["notes"]
    notes[0] |= {"pitch": 64}
    notes[4] |= {"text": "in"}
    del notes[1]
    notes.append({"start": 4, "stop": 6, "pitch": 62, "text": "and"})
    score = sheets.edited(_score(), {"notes": notes})
    assert [note["pitch"] for note in score["notes"]] == [64, 62, 69, 67, 69, 71], "in the order they are sung"
    assert [word["word"] for word in score["words"]] == ["Tea", "and", "two", "Comin", "home"]
    assert score["notes"][3]["syllable"] == "begin" and score["notes"][1]["line"] == 0
    assert ["".join(one.itertext()) for one in ET.fromstring(sheets.musicxml(_song(**{**score, "changes": [[], []], "sections": {}}), score["notes"])).iter("text")][:2] == ["Tea", "and"]


@pytest.mark.parametrize(("change", "says"), [
    ({"bars": {"1": "H7"}}, "'H7' is not a chord"),
    ({"bars": {"9": "C"}}, "no bar 9"),
    ({"bars": {"1": ""}}, "first bar needs a chord"),
    ({"bars": {"1": "C D E F G"}}, "more chords than the bar has beats"),
    ({"notes": [{"start": 0, "stop": 6, "pitch": 60}, {"start": 4, "stop": 8, "pitch": 62}]}, "same time in bar 1"),
    ({"notes": [{"start": 30, "stop": 40, "pitch": 60}]}, "inside the song"),
    ({"notes": [{"start": 0, "stop": 4}]}, "needs start, stop"),
    ({"transpose": 40}, "within -12..12"),
    ({"bpm": 900}, "bpm must"),
])
def test_an_impossible_change_says_why(change, says):
    with pytest.raises(ValueError, match=says):
        sheets.edited(_score(), change)


def test_something_else_is_no_score():
    with pytest.raises(ValueError, match=r"not a song\.json"):
        sheets.edited({"title": "x"}, {})
