"""CLI smoke tests: dry runs never touch the network or a GPU."""

from __future__ import annotations

import json

from wakeword.cli import main


def test_positives_dry_run_prints_a_plan(tmp_path, capsys) -> None:
    code = main(
        [
            "--data-dir", str(tmp_path / "data"),
            "positives",
            "--dry-run",
            "--voices", "af_heart",
            "--texts", "Hey Jarvis",
            "--speeds", "1.0",
            "--blends", "none",
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert '"to_generate": 1' in out
    assert not (tmp_path / "data" / "positives" / "positives.jsonl").exists()


def test_train_dry_run_writes_the_recipe_without_a_gpu(tmp_path, capsys) -> None:
    code = main(
        [
            "--data-dir", str(tmp_path / "data"),
            "train",
            "--dry-run",
            "--skip-gpu-check",
            "--window", "00:00-23:59",
            "--steps", "1000",
        ]
    )
    assert code == 0
    assert (tmp_path / "data" / "models" / "training_parameters.yaml").is_file()
    out = capsys.readouterr().out
    assert "would train for at most" in out
    assert "proxy pause" in out


def test_package_cli_emits_the_pair(tmp_path, capsys) -> None:
    tflite = tmp_path / "best.tflite"
    tflite.write_bytes(b"\x1c\x00\x00\x00TFL3" + b"\x00" * 400)
    code = main(
        [
            "--data-dir", str(tmp_path / "data"),
            "package",
            "--tflite", str(tflite),
            "--model-id", "hey_jarvis_family",
            "--cutoff", "0.90",
            "--window", "4",
            "--gateway-url", "http://gateway:5000",
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "http://gateway:5000/api/homehub/wake-models/upload" in out
    manifest = json.loads((tmp_path / "data" / "models" / "package" / "hey_jarvis_family.json").read_text())
    assert manifest["micro"]["sliding_window_size"] == 4


def test_package_cli_refuses_to_assume_a_gateway(tmp_path, capsys, monkeypatch) -> None:
    monkeypatch.delenv("JARVIS_URL", raising=False)
    tflite = tmp_path / "best.tflite"
    tflite.write_bytes(b"\x1c\x00\x00\x00TFL3" + b"\x00" * 400)
    code = main(
        [
            "--data-dir", str(tmp_path / "data"),
            "package",
            "--tflite", str(tflite),
        ]
    )
    assert code == 1
    assert "JARVIS_URL" in capsys.readouterr().err
