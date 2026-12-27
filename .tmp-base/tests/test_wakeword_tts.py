"""Positives TTS: request shape, plan counts, resume and dry-run."""

from __future__ import annotations

import ast
import base64
import io
import wave
from pathlib import Path

import numpy as np
import pytest

from wakeword import tts
from wakeword.tts import TTSClient, Variant, build_request, generate_positives, plan_variants


def wav_bytes(seconds: float = 0.2, rate: int = 24000, freq: float = 220.0) -> bytes:
    samples = (0.4 * np.sin(2 * np.pi * freq * np.arange(int(seconds * rate)) / rate) * 32767).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(samples.tobytes())
    return buffer.getvalue()


def answering_poster(calls: list, fail_on: set[str] | None = None):
    def poster(url, payload, timeout):
        calls.append((url, payload))
        if fail_on and payload["text"] in fail_on:
            raise tts.TTSUnavailable("synthetic failure")
        return {
            "audio_b64": base64.b64encode(wav_bytes()).decode(),
            "meta": {"sample_rate": 24000, "engine": "kokoro"},
        }

    return poster


def test_kokoro_registry_matches_audio_server() -> None:
    source = Path(tts.__file__).resolve().parents[1] / "audio_server.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "KOKORO_VOICES" for t in node.targets):
            values = ast.literal_eval(node.value)
            assert tuple(values) == tts.KOKORO_VOICES
            return
    raise AssertionError("audio_server.KOKORO_VOICES not found")


def test_plan_is_deduplicated_and_covers_each_voice_kind() -> None:
    plan = plan_variants(
        voices=["af_heart"],
        texts=["Hey Jarvis"],
        speeds=[1.0],
        blends=["af_heart,af_bella"],
        piper_voices=["lessac"],
    )
    assert len(plan) == 3
    assert {v.voice for v in plan} == {"af_heart", "af_heart,af_bella", "piper:lessac"}
    assert len({v.filename for v in plan}) == 3


def test_request_keeps_the_literal_phrasing() -> None:
    body = build_request(Variant(text="Hay Jarvis", voice="af_heart", speed=1.1))
    assert body["normalize"] is False
    assert body["text"] == "Hay Jarvis"
    assert body["speed"] == 1.1


def test_generate_resumes_and_rewrites_manifest(tmp_path: Path) -> None:
    variants = [
        Variant(text="Hey Jarvis", voice="af_heart", speed=1.0),
        Variant(text="Hey Jarvis", voice="af_bella", speed=1.2),
    ]
    calls: list = []
    first = generate_positives(tmp_path, variants, TTSClient(poster=answering_poster(calls)), min_interval=0)
    assert first["generated"] == 2 and first["failed"] == 0
    assert len(calls) == 2
    assert all((tmp_path / v.filename).is_file() for v in variants)
    assert len((tmp_path / "positives.jsonl").read_text().splitlines()) == 2

    def must_not_call(url, payload, timeout):
        raise AssertionError("a present clip must not be requested again")

    second = generate_positives(
        tmp_path, variants, TTSClient(poster=must_not_call), min_interval=0
    )
    assert second["generated"] == 0 and second["skipped"] == 2
    records = tts.load_manifest(tmp_path / "positives.jsonl")
    assert {record["voice"] for record in records} == {"af_heart", "af_bella"}
    assert all(record["target_sample_rate"] == 16000 for record in records)


def test_dry_run_makes_no_request_and_counts_present(tmp_path: Path) -> None:
    variants = [Variant(text="Hey Jarvis", voice="af_heart", speed=1.0)]

    def must_not_call(url, payload, timeout):
        raise AssertionError("dry run touched the network")

    actual = tmp_path / "missing"
    summary = generate_positives(actual, variants, TTSClient(poster=must_not_call), min_interval=0, dry_run=True)
    assert summary["dry_run"] is True
    assert summary["to_generate"] == 1
    generate_positives(actual, variants, TTSClient(poster=answering_poster([])), min_interval=0)
    summary_again = generate_positives(actual, variants, TTSClient(poster=must_not_call), min_interval=0, dry_run=True)
    assert summary_again["present"] == 1 and summary_again["to_generate"] == 0


def test_one_failed_variant_does_not_stop_the_run(tmp_path: Path) -> None:
    variants = [
        Variant(text="Hey Jarvis", voice="af_heart", speed=1.0),
        Variant(text="Hey Jarvis", voice="af_bella", speed=1.0),
    ]
    calls: list = []
    # The poster keys failures by text, so fail the second call explicitly.
    def poster(url, payload, timeout):
        calls.append(payload)
        if len(calls) == 2:
            raise tts.TTSUnavailable("synthetic failure")
        return {"audio_b64": base64.b64encode(wav_bytes()).decode(), "meta": {}}

    summary = generate_positives(tmp_path, variants, TTSClient(poster=poster), min_interval=0)
    assert summary["generated"] == 1
    assert summary["failed"] == 1
    assert summary["errors"][0]["error"] == "synthetic failure"
    assert len((tmp_path / "positives.jsonl").read_text().splitlines()) == 2


def test_speed_outside_server_range_is_rejected() -> None:
    with pytest.raises(ValueError):
        plan_variants(voices=["af_heart"], texts=["Hey"], speeds=[2.5])
