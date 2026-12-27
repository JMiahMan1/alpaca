"""Small WAV helpers: read, resample and write 16 kHz mono 16-bit PCM.

Only numpy and the standard library are used. The TTS server answers at its
own rate (24 kHz Kokoro, 22.05 kHz Piper); everything the trainer consumes is
resampled here so a manifest always means the same thing.
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from wakeword import SAMPLE_RATE


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """A mono float32 signal and its sample rate (multi-channel is averaged)."""
    with wave.open(str(path), "rb") as wav:
        channels = wav.getnchannels()
        width = wav.getsampwidth()
        rate = wav.getframerate()
        frames = wav.readframes(wav.getnframes())
    if width == 2:
        data = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 4:
        data = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
    elif width == 1:
        data = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"unsupported WAV sample width: {width} bytes")
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return data, rate


def resample(samples: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Linear resampling, enough to put a synthetic or TTS clip in the right band."""
    signal = np.asarray(samples, dtype=np.float32)
    if sr_in == sr_out or signal.size == 0:
        return signal
    n_out = max(1, round(signal.size * sr_out / sr_in))
    src = np.arange(signal.size, dtype=np.float64)
    dst = np.linspace(0.0, float(signal.size - 1), n_out)
    return np.interp(dst, src, signal).astype(np.float32)


def normalise_peak(samples: np.ndarray, peak: float = 0.95) -> np.ndarray:
    signal = np.asarray(samples, dtype=np.float32)
    highest = float(np.max(np.abs(signal))) if signal.size else 0.0
    if highest <= 1e-6:
        return signal
    return (signal * (peak / highest)).astype(np.float32)


def write_wav_16k(path: str | Path, samples: np.ndarray, sr: int, peak_normalise: bool = False) -> Path:
    """Write the household training format, resampling and clipping as needed."""
    signal = normalise_peak(samples) if peak_normalise else np.asarray(samples, dtype=np.float32)
    signal = resample(signal, sr, SAMPLE_RATE)
    signal = np.clip(signal, -1.0, 1.0)
    pcm = (signal * 32767.0).astype("<i2")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(target), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(pcm.tobytes())
    return target


def write_wav(path: str | Path, samples: np.ndarray, sr: int, peak_normalise: bool = False) -> Path:
    """Write at the given rate (used for tests and for shifted intermediates)."""
    signal = normalise_peak(samples) if peak_normalise else np.asarray(samples, dtype=np.float32)
    signal = np.clip(signal, -1.0, 1.0)
    pcm = (signal * 32767.0).astype("<i2")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(target), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(int(sr))
        wav.writeframes(pcm.tobytes())
    return target


def duration_s(samples: np.ndarray, sr: int) -> float:
    return round(float(samples.size) / float(sr), 3) if sr else 0.0
