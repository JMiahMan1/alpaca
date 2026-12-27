"""Deterministic child-voice shifting: pitch and vocal-tract (formant) length.

Two operations, both time preserving and both pure numpy:

* ``pitch_shift`` raises the fundamental with a phase vocoder, holding the
  formants roughly in place.
* ``formant_shift`` resamples (which raises formants *and* pitch together) and
  then corrects the pitch back down, so the vocal tract is shorter while the
  voice keeps its original pitch.

``apply_shift`` composes them. The shift amounts come from a stable hash of
the clip name plus a seed, so a rerun produces byte-identical parameters and a
train/test split can never rotate between runs.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from wakeword.audio import normalise_peak, read_wav, write_wav_16k

ShiftMode = Literal["pitch", "formant", "both"]

MODES: tuple[ShiftMode, ...] = ("pitch", "formant", "both")
DEFAULT_MIN_SEMITONES = 4.0
DEFAULT_MAX_SEMITONES = 8.0
DEFAULT_MIN_FORMANT = 1.15
DEFAULT_MAX_FORMANT = 1.30


@dataclass(frozen=True)
class ShiftSpec:
    semitones: float
    formant_ratio: float
    mode: ShiftMode
    seed: int

    def as_dict(self) -> dict[str, float | int | str]:
        return {
            "semitones": round(self.semitones, 3),
            "formant_ratio": round(self.formant_ratio, 4),
            "mode": self.mode,
            "seed": self.seed,
        }


def choose_shift(
    key: str,
    seed: int = 0,
    min_semitones: float = DEFAULT_MIN_SEMITONES,
    max_semitones: float = DEFAULT_MAX_SEMITONES,
    min_formant: float = DEFAULT_MIN_FORMANT,
    max_formant: float = DEFAULT_MAX_FORMANT,
) -> ShiftSpec:
    """A stable pitch/formant pair for one clip name.

    The mode cycles deterministically: pitch alone, formants alone, and both,
    which is what the plan asks for ("separately and together"). Values inside
    each range are drawn from the same seeded stream.
    """
    digest = hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()
    rng = random.Random(int(digest[:16], 16))
    mode = MODES[rng.randrange(len(MODES))]
    semitones = rng.uniform(min_semitones, max_semitones)
    formant = rng.uniform(min_formant, max_formant)
    if mode == "pitch":
        formant = 1.0
    elif mode == "formant":
        semitones = 0.0
    return ShiftSpec(semitones=float(semitones), formant_ratio=float(formant), mode=mode, seed=seed)


# -- phase vocoder ----------------------------------------------------------


def _analysis_window(n_fft: int) -> np.ndarray:
    return np.hanning(n_fft + 1)[:-1].astype(np.float64)


def _stft(signal: np.ndarray, n_fft: int, hop: int) -> np.ndarray:
    window = _analysis_window(n_fft)
    padded = np.pad(np.asarray(signal, dtype=np.float64), (n_fft, n_fft))
    frames = 1 + max(0, (padded.size - n_fft) // hop)
    shape = (frames, n_fft)
    strides = (padded.strides[0] * hop, padded.strides[0])
    view = np.lib.stride_tricks.as_strided(padded, shape=shape, strides=strides)
    return np.fft.rfft(view * window[None, :], axis=1).T


def _istft(spec: np.ndarray, n_fft: int, hop: int, length: int) -> np.ndarray:
    window = _analysis_window(n_fft)
    frames = np.fft.irfft(spec.T, n=n_fft, axis=1) * window[None, :]
    total = hop * (frames.shape[0] - 1) + n_fft
    out = np.zeros(total, dtype=np.float64)
    weight = np.zeros(total, dtype=np.float64)
    for index, frame in enumerate(frames):
        start = index * hop
        out[start:start + n_fft] += frame
        weight[start:start + n_fft] += window**2
    out /= np.maximum(weight, 1e-8)
    return out[:length]


def _time_stretch(signal: np.ndarray, rate: float, n_fft: int = 1024, hop: int = 256) -> np.ndarray:
    """A phase-vocoder stretch. ``rate`` > 1 makes the signal longer."""
    if abs(rate - 1.0) < 1e-9 or signal.size < n_fft:
        return np.asarray(signal, dtype=np.float32)
    spec = _stft(signal, n_fft, hop)
    bins = np.arange(spec.shape[0], dtype=np.float64)
    omega = 2.0 * np.pi * bins / n_fft
    steps = np.arange(0, max(1, spec.shape[1] - 1), rate)
    phase = np.angle(spec[:, 0])
    out = np.empty((spec.shape[0], steps.size), dtype=np.complex128)
    for index, step in enumerate(steps):
        left = int(np.floor(step))
        right = min(left + 1, spec.shape[1] - 1)
        frac = step - left
        column = spec[:, left] * (1.0 - frac) + spec[:, right] * frac
        dphi = np.angle(spec[:, right]) - np.angle(spec[:, left]) - omega * hop
        dphi -= 2.0 * np.pi * np.round(dphi / (2.0 * np.pi))
        phase = phase + omega * hop + dphi
        out[:, index] = np.abs(column) * np.exp(1j * phase)
    target = max(1, round(signal.size * rate))
    return _istft(out, n_fft, hop, target).astype(np.float32)


def _resample_to(signal: np.ndarray, n_out: int) -> np.ndarray:
    if n_out == signal.size or signal.size == 0:
        return np.asarray(signal, dtype=np.float32)
    src = np.arange(signal.size, dtype=np.float64)
    dst = np.linspace(0.0, float(signal.size - 1), n_out)
    return np.interp(dst, src, signal).astype(np.float32)


def _pad_to(signal: np.ndarray, length: int) -> np.ndarray:
    if signal.size >= length:
        return signal[:length].astype(np.float32)
    return np.pad(signal, (0, length - signal.size)).astype(np.float32)


def pitch_shift(samples: np.ndarray, sr: int, semitones: float) -> np.ndarray:
    """Time-preserving pitch shift. Formants move a little; see formant_shift."""
    signal = np.asarray(samples, dtype=np.float32)
    if abs(semitones) < 1e-9 or signal.size == 0:
        return signal.copy()
    ratio = 2.0 ** (float(semitones) / 12.0)
    # Playing the clip faster raises pitch by ratio and shortens it by 1/ratio;
    # the stretch puts the duration back without moving the pitch again.
    faster = _resample_to(signal, max(1, round(signal.size / ratio)))
    restored = _time_stretch(faster, ratio)
    return _pad_to(restored, signal.size)


def formant_shift(samples: np.ndarray, sr: int, ratio: float) -> np.ndarray:
    """Shorten the vocal tract while keeping the fundamental where it was."""
    signal = np.asarray(samples, dtype=np.float32)
    if abs(ratio - 1.0) < 1e-9 or signal.size == 0:
        return signal.copy()
    faster = _resample_to(signal, max(1, round(signal.size / ratio)))
    # The resample moved pitch and formants together; pull only the pitch back.
    corrected = pitch_shift(faster, sr, -12.0 * float(np.log2(ratio)))
    restored = _time_stretch(corrected, ratio)
    return _pad_to(restored, signal.size)


def apply_shift(samples: np.ndarray, sr: int, spec: ShiftSpec) -> np.ndarray:
    """Compose the chosen operations, clipping a ramped edge to avoid clicks."""
    signal = np.asarray(samples, dtype=np.float32)
    if spec.formant_ratio and abs(spec.formant_ratio - 1.0) > 1e-9:
        signal = formant_shift(signal, sr, spec.formant_ratio)
    if spec.semitones and abs(spec.semitones) > 1e-9:
        signal = pitch_shift(signal, sr, spec.semitones)
    signal = normalise_peak(signal, 0.95)
    fade = min(int(0.005 * sr), signal.size // 2)
    if fade > 1:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        signal[:fade] *= ramp
        signal[-fade:] *= ramp[::-1]
    return signal


def selected_for_shift(key: str, fraction: float, seed: int = 0) -> bool:
    """Deterministic membership, so a rerun shifts exactly the same clips."""
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("fraction must be within 0.0..1.0")
    if fraction <= 0.0:
        return False
    if fraction >= 1.0:
        return True
    digest = hashlib.sha256(f"shift:{seed}:{key}".encode()).hexdigest()
    return int(digest[:16], 16) / float(1 << 64) < fraction


def shift_directory(
    source_dir: str | Path,
    out_dir: str | Path,
    fraction: float = 1.0 / 3.0,
    seed: int = 0,
    force: bool = False,
    dry_run: bool = False,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Shift a fraction of the WAVs in ``source_dir`` and write a JSONL manifest."""
    source = Path(source_dir).expanduser()
    target = Path(out_dir).expanduser()
    wavs: Iterable[Path] = sorted(source.glob("*.wav")) if source.is_dir() else []
    chosen = [path for path in wavs if selected_for_shift(path.stem, fraction, seed)]
    if dry_run:
        log(f"plan: {len(chosen)} of {len([p for p in wavs])} clips would be child-shifted into {target}")
        modes: dict[str, int] = {}
        for path in chosen:
            mode = choose_shift(path.stem, seed).mode
            modes[mode] = modes.get(mode, 0) + 1
        log(f"modes: {modes}")
        return {"source": str(source), "planned": len(chosen), "written": 0, "dry_run": True, "modes": modes}
    target.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    written = 0
    for path in chosen:
        destination = target / f"{path.stem}__child.wav"
        spec = choose_shift(path.stem, seed)
        record: dict[str, Any] = {
            "source": path.name,
            "file": destination.name,
            **spec.as_dict(),
        }
        if destination.is_file() and not force:
            record["skipped"] = True
            records.append(record)
            continue
        samples, rate = read_wav(path)
        shifted = apply_shift(samples, rate, spec)
        write_wav_16k(destination, shifted, rate)
        record.update({"seconds": round(shifted.size / float(rate), 3), "sha256": hashlib.sha256(destination.read_bytes()).hexdigest()})
        records.append(record)
        written += 1
        log(f"shifted {path.name} ({spec.mode}) -> {destination.name}")
    manifest = target / "shifted.jsonl"
    manifest.write_text("".join(json.dumps(item, sort_keys=True) + "\n" for item in records), encoding="utf-8")
    return {
        "source": str(source),
        "planned": len(chosen),
        "written": written,
        "skipped": len(chosen) - written,
        "manifest": str(manifest),
    }
