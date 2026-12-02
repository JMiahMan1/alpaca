"""Guarded MixedNet training: quiet window, GPU headroom, checkpoints, resume.

The RTX 4060 is shared with the household's chat model. This module does not
change the proxy; it refuses to start outside the quiet window, refuses to take
GPU memory another process is using, caps TensorFlow to the free slice, and
stops at the window's end with the recipe's 1,000-step checkpoints intact.

The only thing it runs is the pinned microWakeWord recipe. That repo is cloned
by ``wakeword.upstream`` when a run starts, never at import.
"""

from __future__ import annotations

import datetime as dt
import os
import re
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from wakeword.config import models_dir, negatives_dir, positives_dir, shifted_dir

DEFAULT_QUIET_WINDOW = "01:00-06:00"
DEFAULT_TRAIN_STEPS = 30000
DEFAULT_CHECKPOINT_STEPS = 1000
DEFAULT_NEGATIVE_WEIGHT = 3.0


@dataclass(frozen=True)
class QuietWindow:
    start: dt.time
    end: dt.time

    @classmethod
    def parse(cls, value: str) -> QuietWindow:
        match = re.fullmatch(r"\s*(\d{1,2}):(\d{2})\s*-\s*(\d{1,2}):(\d{2})\s*", value)
        if not match:
            raise ValueError("quiet window must look like 01:00-06:00")
        hours_a, minutes_a, hours_b, minutes_b = (int(part) for part in match.groups())
        if hours_a > 23 or hours_b > 23 or minutes_a > 59 or minutes_b > 59:
            raise ValueError("quiet window has an out-of-range time")
        start = dt.time(hours_a, minutes_a)
        end = dt.time(hours_b, minutes_b)
        if start == end:
            raise ValueError("quiet window start and end are the same")
        return cls(start=start, end=end)

    def contains(self, now: dt.datetime | dt.time | None = None) -> bool:
        moment = _as_time(now)
        if self.start < self.end:
            return self.start <= moment < self.end
        return moment >= self.start or moment < self.end

    def seconds_until_end(self, now: dt.datetime | None = None) -> float:
        moment = now or dt.datetime.now()
        if not self.contains(moment):
            return 0.0
        today = moment.date()
        candidate = dt.datetime.combine(today, self.end)
        if candidate <= moment:
            candidate = dt.datetime.combine(today + dt.timedelta(days=1), self.end)
        return max(0.0, (candidate - moment).total_seconds())


def _as_time(value: dt.datetime | dt.time | None) -> dt.time:
    if value is None:
        return dt.datetime.now().time()
    if isinstance(value, dt.datetime):
        return value.time()
    return value


def quiet_window_ok(window: QuietWindow, now: dt.datetime | None = None, force: bool = False) -> bool:
    return bool(force or window.contains(now))


def ensure_quiet_or_raise(window: QuietWindow, now: dt.datetime | None = None, force: bool = False) -> None:
    if quiet_window_ok(window, now, force=force):
        return
    raise RuntimeError(
        f"outside the quiet window {window.start.strftime('%H:%M')}-{window.end.strftime('%H:%M')}; "
        "rerun inside it or pass --force (the household shares this GPU)"
    )


def read_gpu_memory() -> tuple[int, int]:
    """(free_mb, total_mb) for the first GPU, via nvidia-smi."""
    done = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode != 0 or not done.stdout.strip():
        raise RuntimeError("nvidia-smi is unavailable; run this on the GPU training box")
    first = done.stdout.strip().splitlines()[0]
    free, total = (int(part.strip()) for part in first.split(",")[:2])
    return free, total


def gpu_budget(free_mb: int, total_mb: int, min_free_mb: int = 2048) -> dict[str, Any]:
    """The share of the card training may claim, in MB and as a fraction."""
    if total_mb <= 0:
        raise ValueError("total GPU memory must be positive")
    if free_mb < min_free_mb:
        raise RuntimeError(
            f"only {free_mb} MB of GPU memory is free (need at least {min_free_mb}); "
            "wait for the chat model to unload or stop other GPU work"
        )
    usable = max(0, free_mb - 512)  # leave headroom for TensorFlow's allocator
    return {
        "free_mb": free_mb,
        "total_mb": total_mb,
        "usable_mb": usable,
        "fraction": round(usable / float(total_mb), 4),
        "bytes": usable * 1024 * 1024,
    }


def training_features(train_root: str | Path, negative_root: str | Path, tv_negative: str | Path) -> list[dict[str, Any]]:
    """The feature sets, with the TV negatives weighted harder than speech."""
    datasets = Path(negative_root) / "negative_datasets"
    return [
        {
            "features_dir": str(Path(train_root) / "generated_augmented_features"),
            "sampling_weight": 2.0,
            "penalty_weight": 1.0,
            "truth": True,
            "truncation_strategy": "truncate_start",
            "type": "mmap",
        },
        {
            "features_dir": str(datasets / "speech"),
            "sampling_weight": 10.0,
            "penalty_weight": 1.0,
            "truth": False,
            "truncation_strategy": "random",
            "type": "mmap",
        },
        {
            "features_dir": str(datasets / "dinner_party"),
            "sampling_weight": 10.0,
            "penalty_weight": 1.0,
            "truth": False,
            "truncation_strategy": "random",
            "type": "mmap",
        },
        {
            "features_dir": str(datasets / "no_speech"),
            "sampling_weight": 5.0,
            "penalty_weight": 1.0,
            "truth": False,
            "truncation_strategy": "random",
            "type": "mmap",
        },
        {
            "features_dir": str(Path(negative_root) / "near_phrases"),
            "sampling_weight": 8.0,
            "penalty_weight": 1.0,
            "truth": False,
            "truncation_strategy": "random",
            "type": "mmap",
        },
        {
            "features_dir": str(Path(tv_negative)),
            "sampling_weight": 10.0,
            "penalty_weight": 1.5,
            "truth": False,
            "truncation_strategy": "random",
            "type": "mmap",
        },
        {
            "features_dir": str(datasets / "dinner_party_eval"),
            "sampling_weight": 0.0,
            "penalty_weight": 1.0,
            "truth": False,
            "truncation_strategy": "split",
            "type": "mmap",
        },
    ]


def build_training_config(
    train_dir: str | Path,
    train_root: str | Path,
    negative_root: str | Path,
    tv_negative: str | Path,
    steps: int = DEFAULT_TRAIN_STEPS,
    checkpoint_steps: int = DEFAULT_CHECKPOINT_STEPS,
    negative_class_weight: float = DEFAULT_NEGATIVE_WEIGHT,
) -> dict[str, Any]:
    """The YAML recipe: 40 mel features at 10 ms, MixedNet, SpecAugment."""
    return {
        "window_step_ms": 10,
        "train_dir": str(train_dir),
        "features": training_features(train_root, negative_root, tv_negative),
        "training_steps": [int(steps)],
        "positive_class_weight": [1.0],
        "negative_class_weight": [float(negative_class_weight)],
        "learning_rates": [0.001],
        "batch_size": 128,
        "time_mask_max_size": [2],
        "time_mask_count": [2],
        "freq_mask_max_size": [5],
        "freq_mask_count": [2],
        "eval_step_interval": int(checkpoint_steps),
        "clip_duration_ms": 1500,
        "target_minimization": 0.5,
        "minimization_metric": "ambient_false_positives_per_hour",
        "maximization_metric": "average_viable_recall",
    }


def write_training_config(path: str | Path, config: dict[str, Any]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return target


MODEL_ARGS = [
    "mixednet",
    "--pointwise_filters", "64,64,64,64",
    "--repeat_in_block", "1, 1, 1, 1",
    "--mixconv_kernel_sizes", "[5], [7,11], [9,15], [23]",
    "--residual_connection", "0,0,0,0",
    "--first_conv_filters", "32",
    "--first_conv_kernel_size", "5",
    "--stride", "3",
]


def training_command(microwakeword_dir: str | Path, config_path: str | Path, resume: bool = True) -> list[str]:
    """The command that runs the pinned recipe through the TensorFlow cap."""
    wrapper = Path(__file__).with_name("tf_cap.py")
    return [
        sys.executable,
        str(wrapper),
        "--mww-dir", str(Path(microwakeword_dir).expanduser()),
        "--",
        "-m", "microwakeword.model_train_eval",
        "--training_config", str(Path(config_path).expanduser()),
        "--train", "1",
        "--restore_checkpoint", "1" if resume else "0",
        "--test_tf_nonstreaming", "0",
        "--test_tflite_nonstreaming", "0",
        "--test_tflite_nonstreaming_quantized", "0",
        "--test_tflite_streaming", "0",
        "--test_tflite_streaming_quantized", "1",
        "--use_weights", "best_weights",
        *MODEL_ARGS,
    ]


def home_model_commands(env_path: str = ".env") -> dict[str, str]:
    """The reversible pause/resume commands printed by a dry run.

    They call the real ``python -m wakeword proxy`` implementation, which saves
    the current ``PROXY_HOME_MODEL`` line and restores it exactly. Nothing here
    is executed.
    """
    base = "python -m wakeword proxy"
    return {
        "pause": f"{base} pause --env {env_path}",
        "resume": f"{base} resume --env {env_path}",
        "status": f"{base} status --env {env_path}",
        "compose": "sudo docker compose up -d alpaca-proxy",
    }


def run_training(
    microwakeword_dir: str | Path,
    config_path: str | Path,
    window: QuietWindow,
    force: bool = False,
    now: dt.datetime | None = None,
    resume: bool = True,
    dry_run: bool = False,
    free_mb: int | None = None,
    total_mb: int | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Check the guards, then run until the quiet window closes."""
    moment = now or dt.datetime.now()
    ensure_quiet_or_raise(window, moment, force=force)
    if free_mb is None or total_mb is None:
        if dry_run:
            budget: dict[str, Any] = {
                "free_mb": None,
                "total_mb": None,
                "usable_mb": None,
                "fraction": None,
                "bytes": 0,
            }
        else:
            free_mb, total_mb = read_gpu_memory()
            budget = gpu_budget(free_mb, total_mb)
    else:
        budget = gpu_budget(free_mb, total_mb)
    remaining = window.seconds_until_end(moment) if not force else 6 * 3600.0
    command = training_command(microwakeword_dir, config_path, resume=resume)
    plan = {
        "command": command,
        "gpu": budget,
        "window": f"{window.start.strftime('%H:%M')}-{window.end.strftime('%H:%M')}",
        "max_runtime_s": int(remaining),
        "resume": resume,
        "home_model": home_model_commands(),
    }
    if dry_run:
        log(f"would train for at most {int(remaining)} s using {budget['usable_mb']} MB of GPU memory")
        log(" ".join(command))
        log("pause the proxy first: " + plan["home_model"]["pause"])
        return plan
    env = dict(os.environ)
    env["WAKEWORD_GPU_MEMORY_BYTES"] = str(budget["bytes"])
    env["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
    log(f"training for at most {int(remaining)} s; cap {budget['usable_mb']} MB")
    process = subprocess.Popen(command, env=env)
    try:
        code = process.wait(timeout=max(30.0, remaining))
    except subprocess.TimeoutExpired:
        log("quiet window closed; asking training to stop at its last checkpoint")
        process.terminate()
        try:
            code = process.wait(timeout=120)
        except subprocess.TimeoutExpired:
            process.kill()
            code = process.wait()
    plan["exit_code"] = code
    plan["stopped_at_window_end"] = code != 0
    return plan


def default_paths(data_root: str | Path) -> dict[str, Path]:
    root = Path(data_root)
    return {
        "train_dir": models_dir(root) / "training",
        "train_root": root,
        "negative_root": negatives_dir(root),
        "tv_negative": negatives_dir(root) / "tv",
        "config": models_dir(root) / "training_parameters.yaml",
        "positives": positives_dir(root),
        "shifted": shifted_dir(root),
    }
