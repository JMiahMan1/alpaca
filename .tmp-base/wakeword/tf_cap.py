"""Run a module with TensorFlow capped to the GPU memory the quiet window left.

``wakeword.train.training_command`` puts this in front of the pinned
microWakeWord entry point. TensorFlow reads ``WAKEWORD_GPU_MEMORY_BYTES`` and
gets a logical device limited to it, so a training run cannot evict a model
that is still resident. If TensorFlow is not installed (for example on a
non-training developer machine) the wrapper says so plainly.
"""

from __future__ import annotations

import argparse
import os
import runpy
import sys
from pathlib import Path


def cap_tensorflow(byte_limit: int) -> str:
    try:
        import tensorflow as tf
    except Exception as exc:  # pragma: no cover - only the training image has TF
        raise SystemExit(
            "TensorFlow is not installed; run training inside the wakeword image "
            f"(import failed: {type(exc).__name__})"
        ) from exc
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus or byte_limit <= 0:
        return "no GPU limit applied" if not gpus else "no limit requested"
    try:
        tf.config.set_logical_device_configuration(
            gpus[0],
            [tf.config.LogicalDeviceConfiguration(memory_limit=int(byte_limit))],
        )
    except RuntimeError as exc:  # pragma: no cover - TF already initialised
        return f"TensorFlow was already initialised, limit not applied: {exc}"
    return f"GPU 0 capped at {byte_limit // (1024 * 1024)} MB"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mww-dir", required=True, help="checkout of the pinned microWakeWord repo")
    parser.add_argument("rest", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    rest = list(args.rest)
    if rest and rest[0] == "--":
        rest = rest[1:]
    mww = Path(args.mww_dir).expanduser()
    if not mww.is_dir():
        raise SystemExit(f"microWakeWord checkout not found: {mww}")
    sys.path.insert(0, str(mww))
    limit = int(os.getenv("WAKEWORD_GPU_MEMORY_BYTES", "0") or 0)
    print(cap_tensorflow(limit), flush=True)
    if not rest:
        raise SystemExit("nothing to run: pass '-- -m <module> ...'")
    if rest[0] == "-m":
        if len(rest) < 2:
            raise SystemExit("-m needs a module name")
        module = rest[1]
        sys.argv = [module, *rest[2:]]
        runpy.run_module(module, run_name="__main__", alter_sys=True)
        return 0
    sys.argv = rest
    runpy.run_path(rest[0], run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
