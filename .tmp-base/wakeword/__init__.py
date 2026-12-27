"""Household wake word training pipeline for "Hey Jarvis" (microWakeWord v2).

The package is deliberately dependency-light: numpy is the only third-party
import needed for the audio path, and every network or GPU step is opt-in at
run time. Nothing here downloads, synthesises or trains when a module is
imported, which keeps the hermetic test suite honest.

Steps map to the CLI subcommands:

    positives        TTS positives from the alpaca audio-server
    shift            deterministic child pitch/formant shifted copies
    import-family    the household's own recordings (private, LAN-only)
    negatives        near phrases and microWakeWord's feature downloads
    features         augmentation and feature-generation config
    train            guarded MixedNet training in a quiet window
    evaluate         false accepts per hour, false rejects, ship verdict
    package          HomeHub-ready manifest + .tflite + sha256
"""

from __future__ import annotations

__all__ = ["SAMPLE_RATE", "__version__"]

#: The household training format, and the Echo's input format.
SAMPLE_RATE = 16000
__version__ = "1.0.0"
