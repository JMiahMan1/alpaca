"""Training guards: quiet window, GPU budget, recipe shape, pause commands."""

from __future__ import annotations

import datetime as dt

import pytest

from wakeword.train import (
    QuietWindow,
    build_training_config,
    ensure_quiet_or_raise,
    gpu_budget,
    home_model_commands,
    quiet_window_ok,
    training_command,
    write_training_config,
)


def at(hour: int, minute: int = 0) -> dt.datetime:
    return dt.datetime(2026, 12, 2, hour, minute)


def test_quiet_window_contains_and_wraps() -> None:
    window = QuietWindow.parse("01:00-06:00")
    assert window.contains(at(3))
    assert not window.contains(at(12))
    assert window.contains(dt.time(1, 0))
    overnight = QuietWindow.parse("23:00-02:00")
    assert overnight.contains(at(23, 30))
    assert overnight.contains(at(1, 30))
    assert not overnight.contains(at(12))


def test_seconds_until_end_counts_to_the_window_edge() -> None:
    window = QuietWindow.parse("01:00-06:00")
    assert window.seconds_until_end(at(5, 0)) == pytest.approx(3600)
    assert window.seconds_until_end(at(12)) == 0.0


def test_bad_windows_are_rejected() -> None:
    for value in ("", "1-6", "25:00-26:00", "01:00-01:00"):
        with pytest.raises(ValueError):
            QuietWindow.parse(value)


def test_guard_refuses_outside_and_force_overrides() -> None:
    window = QuietWindow.parse("01:00-06:00")
    assert quiet_window_ok(window, at(12)) is False
    assert quiet_window_ok(window, at(12), force=True) is True
    with pytest.raises(RuntimeError, match="outside the quiet window"):
        ensure_quiet_or_raise(window, at(12))
    ensure_quiet_or_raise(window, at(12), force=True)


def test_gpu_budget_leaves_headroom_and_refuses_a_busy_card() -> None:
    budget = gpu_budget(free_mb=6000, total_mb=8192, min_free_mb=2048)
    assert budget["usable_mb"] == 5488
    assert 0 < budget["fraction"] < 1
    with pytest.raises(RuntimeError, match="GPU memory"):
        gpu_budget(free_mb=1024, total_mb=8192)


def test_recipe_has_40_by_10_features_specaugment_and_tv_weight(tmp_path) -> None:
    config = build_training_config(
        train_dir=tmp_path / "training",
        train_root=tmp_path,
        negative_root=tmp_path / "negatives",
        tv_negative=tmp_path / "negatives" / "tv",
        checkpoint_steps=1000,
    )
    assert config["window_step_ms"] == 10
    assert config["eval_step_interval"] == 1000
    assert config["negative_class_weight"] == [3.0]
    assert config["time_mask_max_size"] == [2]
    assert config["freq_mask_max_size"] == [5]
    assert config["minimization_metric"] == "ambient_false_positives_per_hour"
    tv = next(row for row in config["features"] if row["features_dir"].endswith("/tv"))
    assert tv["penalty_weight"] == 1.5
    speech = next(row for row in config["features"] if row["features_dir"].endswith("/speech"))
    assert speech["features_dir"].endswith("/negative_datasets/speech")
    path = write_training_config(tmp_path / "training_parameters.yaml", config)
    text = path.read_text()
    assert "window_step_ms: 10" in text
    assert "mixednet" not in text


def test_training_command_is_pinned_and_resumable(tmp_path) -> None:
    command = training_command(tmp_path / "microWakeWord", tmp_path / "training.yaml", resume=True)
    joined = " ".join(command)
    assert "tf_cap.py" in joined
    assert "microwakeword.model_train_eval" in joined
    assert "--restore_checkpoint 1" in joined
    assert "mixednet" in command
    no_resume = training_command(tmp_path / "mww", tmp_path / "t.yaml", resume=False)
    assert "--restore_checkpoint 0" in " ".join(no_resume)


def test_home_model_commands_call_the_reversible_cli() -> None:
    commands = home_model_commands(".env")
    assert commands["pause"] == "python -m wakeword proxy pause --env .env"
    assert commands["resume"] == "python -m wakeword proxy resume --env .env"
    assert commands["status"] == "python -m wakeword proxy status --env .env"
    assert commands["compose"] == "sudo docker compose up -d alpaca-proxy"
    assert "sed " not in commands["pause"]
