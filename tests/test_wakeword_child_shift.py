"""Child shift: pitch ratio on a tone, formant length, deterministic seeds."""

from __future__ import annotations

import numpy as np

from wakeword.audio import write_wav
from wakeword.child_shift import (
    apply_shift,
    choose_shift,
    formant_shift,
    pitch_shift,
    selected_for_shift,
    shift_directory,
)

SR = 16000


def tone(freq: float = 200.0, seconds: float = 1.0) -> np.ndarray:
    return (0.6 * np.sin(2 * np.pi * freq * np.arange(int(seconds * SR)) / SR)).astype(np.float32)


def peak_hz(signal: np.ndarray) -> float:
    window = np.hanning(signal.size)
    spectrum = np.abs(np.fft.rfft(signal * window))
    freqs = np.fft.rfftfreq(signal.size, 1.0 / SR)
    return float(freqs[int(np.argmax(spectrum))])


def test_pitch_rises_by_the_expected_ratio() -> None:
    source = tone(200.0)
    for semitones in (4.0, 7.0):
        shifted = pitch_shift(source, SR, semitones)
        assert shifted.size == source.size
        expected = 200.0 * 2 ** (semitones / 12.0)
        assert abs(peak_hz(shifted) - expected) < 4.0


def test_pitch_can_fall_too() -> None:
    shifted = pitch_shift(tone(300.0), SR, -5.0)
    expected = 300.0 * 2 ** (-5.0 / 12.0)
    assert abs(peak_hz(shifted) - expected) < 4.0


def test_formant_shift_keeps_pitch_and_length() -> None:
    source = tone(200.0)
    shifted = formant_shift(source, SR, 1.3)
    assert shifted.size == source.size
    assert abs(peak_hz(shifted) - 200.0) < 6.0


def test_choose_shift_is_deterministic_and_in_range() -> None:
    first = choose_shift("clip-001", seed=7)
    assert first == choose_shift("clip-001", seed=7)
    assert first != choose_shift("clip-002", seed=7)
    assert 0.0 <= first.semitones <= 8.0
    assert 1.0 <= first.formant_ratio <= 1.30
    modes = {choose_shift(f"clip-{index}", seed=7).mode for index in range(30)}
    assert modes == {"pitch", "formant", "both"}


def test_apply_shift_comboses_and_stays_finite() -> None:
    source = tone(180.0, seconds=0.5)
    spec = choose_shift("any", seed=3)
    shifted = apply_shift(source, SR, spec)
    assert shifted.size == source.size
    assert np.isfinite(shifted).all()
    assert float(np.max(np.abs(shifted))) <= 1.0


def test_selection_is_stable_and_bounded() -> None:
    assert selected_for_shift("a", 0.0) is False
    assert selected_for_shift("a", 1.0) is True
    picks = [selected_for_shift(f"clip-{i}", 0.33, seed=4) for i in range(200)]
    assert picks == [selected_for_shift(f"clip-{i}", 0.33, seed=4) for i in range(200)]
    assert 0 < sum(picks) < 200


def test_shift_directory_writes_manifest(tmp_path) -> None:
    source = tmp_path / "base"
    source.mkdir()
    for index in range(4):
        write_wav(source / f"clip-{index}.wav", tone(200.0, 0.3), SR)
    out = tmp_path / "shifted"
    result = shift_directory(source, out, fraction=1.0, seed=2)
    assert result["written"] == 4
    records = (out / "shifted.jsonl").read_text().splitlines()
    assert len(records) == 4
    assert all((out / f"clip-{index}__child.wav").is_file() for index in range(4))

    result_again = shift_directory(source, out, fraction=1.0, seed=2)
    assert result_again["written"] == 0
    assert result_again["skipped"] == 4
