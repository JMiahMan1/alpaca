"""HomeHub package: manifest contract, sha256, tflite guard, upload curl."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from wakeword.evaluate import evaluate
from wakeword.package import (
    MODEL_MAX_BYTES,
    PackageError,
    build_manifest,
    cutoff_value,
    is_tflite,
    package_model,
    sha256_file,
    upload_curl,
)


def fake_tflite(path: Path, size: int = 512) -> Path:
    path.write_bytes(b"\x1c\x00\x00\x00TFL3" + b"\x00" * (size - 8))
    return path


def test_tflite_header_is_recognised(tmp_path) -> None:
    good = fake_tflite(tmp_path / "good.tflite")
    bad = tmp_path / "bad.tflite"
    bad.write_bytes(b"not a flatbuffer")
    assert is_tflite(good) is True
    assert is_tflite(bad) is False


def test_manifest_matches_the_homehub_v2_contract() -> None:
    manifest = build_manifest(
        model_id="hey_jarvis_family",
        model_name="hey_jarvis_family.tflite",
        cutoff=0.901,
        window=4,
        sha256="a" * 64,
    )
    assert manifest["type"] == "micro"
    assert manifest["version"] == 2
    assert manifest["wake_word"] == "Hey Jarvis"
    assert manifest["model"] == "hey_jarvis_family.tflite"
    assert manifest["micro"]["probability_cutoff"] == 0.901
    assert manifest["micro"]["sliding_window_size"] == 4
    assert manifest["micro"]["feature_step_size"] == 10
    assert manifest["homehub"]["sha256"] == "a" * 64


def test_manifest_rejects_bad_values() -> None:
    with pytest.raises(PackageError):
        build_manifest("id", "x.tflite", cutoff=1.2, window=4)
    with pytest.raises(PackageError):
        build_manifest("id", "x.tflite", cutoff=0.9, window=0)
    with pytest.raises(PackageError):
        build_manifest("bad id", "x.tflite", cutoff=0.9, window=4)
    with pytest.raises(PackageError):
        build_manifest("id", "../x.tflite", cutoff=0.9, window=4)


def test_package_writes_manifest_model_and_sha256(tmp_path) -> None:
    source = fake_tflite(tmp_path / "best.tflite")
    out = tmp_path / "package"
    result = package_model(
        source,
        out,
        model_id="hey_jarvis_family",
        cutoff=0.90,
        window=4,
        gateway_url="http://gateway:5000",
    )
    assert Path(result["manifest"]).is_file()
    assert Path(result["model"]).is_file()
    digest = hashlib.sha256((out / "hey_jarvis_family.tflite").read_bytes()).hexdigest()
    assert result["sha256"] == digest
    sidecar = (out / "hey_jarvis_family.tflite.sha256").read_text()
    assert digest in sidecar and "hey_jarvis_family.tflite" in sidecar
    manifest = json.loads((out / "hey_jarvis_family.json").read_text())
    assert manifest["model"] == "hey_jarvis_family.tflite"
    assert manifest["micro"]["probability_cutoff"] == 0.9


def test_upload_curl_names_the_gateway_route_and_both_files(tmp_path) -> None:
    command = upload_curl(tmp_path, "hey_jarvis_family", "http://gateway:5000")
    assert command.startswith("curl -fsS -X POST http://gateway:5000/api/homehub/wake-models/upload")
    assert "-F manifest=@" + str(tmp_path / "hey_jarvis_family.json") in command
    assert "-F model=@" + str(tmp_path / "hey_jarvis_family.tflite") in command
    assert "-F model_id=hey_jarvis_family" in command


def test_package_refuses_a_non_tflite_or_an_oversized_model(tmp_path) -> None:
    bad = tmp_path / "bad.tflite"
    bad.write_bytes(b"nope")
    with pytest.raises(PackageError, match="TFL3"):
        package_model(bad, tmp_path / "out", gateway_url="http://gateway:5000")
    huge = tmp_path / "huge.tflite"
    huge.write_bytes(b"\x1c\x00\x00\x00TFL3" + b"\x00" * (MODEL_MAX_BYTES + 1))
    with pytest.raises(PackageError, match="cap"):
        package_model(huge, tmp_path / "out", gateway_url="http://gateway:5000")


def test_sha256_file_streams_the_whole_file(tmp_path) -> None:
    payload = tmp_path / "payload.bin"
    payload.write_bytes(b"x" * 3000)
    assert sha256_file(payload) == hashlib.sha256(b"x" * 3000).hexdigest()


def homehub_cutoff_ok(value: object) -> bool:
    """A copy of HomeHub's validate_manifest rule: strictly between 0 and 1."""
    return isinstance(value, int | float) and 0 < value < 1


@pytest.mark.parametrize(
    ("evaluated", "expected"),
    [(0.996, 0.996), (0.9999, 0.9999), (0.004, 0.004), (0.5, 0.5)],
)
def test_packaged_cutoffs_stay_inside_homehubs_strict_range(
    tmp_path, evaluated: float, expected: float
) -> None:
    source = fake_tflite(tmp_path / f"best-{evaluated}.tflite")
    out = tmp_path / "package"
    result = package_model(
        source,
        out,
        model_id="hey_jarvis_family",
        cutoff=evaluated,
        window=4,
        gateway_url="http://gateway:5000",
    )
    manifest = json.loads(Path(result["manifest"]).read_text())
    packaged = manifest["micro"]["probability_cutoff"]
    assert homehub_cutoff_ok(packaged), packaged
    assert packaged == expected
    assert result["cutoff"] == packaged


def test_cutoff_clamps_instead_of_rounding_to_zero_or_one() -> None:
    assert cutoff_value(0.99996) == 0.9999
    assert cutoff_value(0.00004) == 0.0001


def test_upload_curl_uses_jarvis_url_from_the_environment(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("JARVIS_URL", "http://jarvis.lan:8080/")
    command = upload_curl(tmp_path, "hey_jarvis_family")
    assert command.startswith(
        "curl -fsS -X POST http://jarvis.lan:8080/api/homehub/wake-models/upload"
    )


def test_package_requires_a_gateway_url_before_writing(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("JARVIS_URL", raising=False)
    source = fake_tflite(tmp_path / "best.tflite")
    with pytest.raises(PackageError, match="JARVIS_URL"):
        package_model(source, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_custom_cutoffs_report_exactly_and_package_the_chosen_one(tmp_path) -> None:
    ambient = np.zeros(3000)
    ambient[1000:1004] = 0.99
    report = evaluate(
        {
            "window": 4,
            "ambient": {"streams": [ambient], "hours": 0.025},
            "positives": {"tts": [[0.99] * 8], "child_shifted": [], "family": []},
        },
        cutoffs=[0.99, 0.995],
    )
    assert [row["cutoff"] for row in report["cutoff_table"]] == [0.99, 0.995]
    # 0.99 trips the FA gate, so the evaluated 0.995 is chosen and must survive.
    assert report["selected"]["cutoff"] == 0.995
    source = fake_tflite(tmp_path / "best.tflite")
    result = package_model(
        source,
        tmp_path / "package",
        model_id="hey_jarvis_family",
        cutoff=float(report["selected"]["cutoff"]),
        window=4,
        gateway_url="http://gateway:5000",
    )
    manifest = json.loads(Path(result["manifest"]).read_text())
    assert manifest["micro"]["probability_cutoff"] == 0.995
