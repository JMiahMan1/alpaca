"""The mixing desk, on real sound through real ffmpeg."""
import base64
import io
import shutil
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import audio_edit

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg does the mixing")


def tone(hz=440.0, seconds=2.0, level=0.2, rate=44100):
    t = np.arange(int(seconds * rate)) / rate
    pcm = (np.sin(2 * np.pi * hz * t) * level * 32767).astype("<i2")
    out = io.BytesIO()
    with wave.open(out, "wb") as sound:
        sound.setnchannels(1)
        sound.setsampwidth(2)
        sound.setframerate(rate)
        sound.writeframes(pcm.tobytes())
    return base64.b64encode(out.getvalue()).decode()


def heard(sound):
    with wave.open(io.BytesIO(sound), "rb") as file:
        data = np.frombuffer(file.readframes(file.getnframes()), "<i2").astype(float) / 32768
        return data.reshape(-1, file.getnchannels()), file.getframerate()


def pitch(part, rate):
    return np.argmax(np.abs(np.fft.rfft(part[:, 0]))) * rate / len(part)


def test_tracks_are_moved_cut_and_joined():
    sound, meta = audio_edit.mix({"lufs": False, "tracks": [
        {"audio_b64": tone(440), "to_s": 1},
        {"audio_b64": tone(880), "start_s": 2, "from_s": 0.5, "to_s": 1.5}]})
    data, rate = heard(sound)
    assert (data.shape[1], rate) == (2, 48000) and meta["duration_s"] == pytest.approx(3, abs=0.05)
    assert pitch(data[: rate // 2], rate) == pytest.approx(440, abs=4)
    assert np.abs(data[int(1.2 * rate) : int(1.9 * rate)]).max() < 0.001, "a gap stays silent"
    assert pitch(data[int(2.2 * rate) : int(2.8 * rate)], rate) == pytest.approx(880, abs=4)


def test_key_and_tempo_change_without_each_other():
    higher, meta = audio_edit.mix({"tracks": [{"audio_b64": tone(440, 4), "semitones": 12}]})
    data, rate = heard(higher)
    assert meta["duration_s"] == pytest.approx(4, abs=0.15) and pitch(data[rate : 3 * rate], rate) == pytest.approx(880, abs=8)
    faster, meta = audio_edit.mix({"tracks": [{"audio_b64": tone(440, 4), "tempo": 2}]})
    data, rate = heard(faster)
    assert meta["duration_s"] == pytest.approx(2, abs=0.15) and pitch(data[rate // 2 : rate * 3 // 2], rate) == pytest.approx(440, abs=8)


def test_left_and_right_fades_and_the_common_level():
    sound, meta = audio_edit.mix({"tracks": [{"audio_b64": tone(440, 5, 0.02), "pan": -1, "fade_out_s": 2}]})
    data, rate = heard(sound)
    assert np.abs(data[:, 0]).max() > 0.1 and np.abs(data[:, 1]).max() < 0.001
    assert np.abs(data[-rate // 10 :]).max() < 0.1 * np.abs(data[rate : 2 * rate]).max()
    assert meta["lufs"] == pytest.approx(-14, abs=1.5)


def test_loud_tracks_together_never_go_over_the_top():
    _sound, meta = audio_edit.mix({"lufs": -6, "tracks": [{"audio_b64": tone(440, 3, 0.95)}] * 4})
    assert meta["peak_db"] <= -0.8


@pytest.mark.parametrize("kind,start", [("mp3", (b"ID3", b"\xff\xfb")), ("flac", (b"fLaC",)), ("wav", (b"RIFF",))])
def test_the_file_is_what_was_asked_for(kind, start):
    sound, meta = audio_edit.mix({"format": kind, "tracks": [{"audio_b64": "data:audio/wav;base64," + tone()}]})
    assert sound.startswith(start) and meta["format"] == kind


@pytest.mark.parametrize("wrong,why", [
    ({"tracks": []}, "1 to"), ({"tracks": [{}]}, "audio_b64 is required"), ({"format": "exe", "tracks": [{}]}, "format"),
    ({"tracks": [{"audio_b64": base64.b64encode(b"not a sound").decode()}]}, "not a sound|could not be worked on"),
    ({"tracks": [{"audio_b64": "AAAA", "tempo": 9}]}, "tempo"), ({"tracks": [{"audio_b64": "AAAA", "pan": "x"}]}, "number"),
    ({"tracks": [{"audio_b64": tone(), "from_s": 9}]}, "after the end"),
    ({"tracks": [{"audio_b64": "AAAA", "from_s": 2, "to_s": 1}]}, "after from_s"),
])
def test_what_is_wrong_is_said(wrong, why):
    with pytest.raises(audio_edit.EditError, match=why):
        audio_edit.mix(wrong)


def test_a_flac_says_how_long_it_is():
    """Written through a pipe the length stays 0, and the speech engine then wants room for a sound without end."""
    sound = audio_edit.flac_of([0.1, -0.1] * 12000, 24000)
    assert int.from_bytes(sound[18:26], "big") & (1 << 36) - 1 == 24000
