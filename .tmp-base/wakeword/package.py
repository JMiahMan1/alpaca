"""Emit the HomeHub upload pair: a v2 manifest, the .tflite, and a sha256.

The manifest shape is the one ESPHome's official models use and HomeHub's
``validate_manifest`` accepts: ``type`` ``micro``, ``wake_word``, ``model`` a
plain filename in the same folder, ``version`` 2, and a ``micro`` section with
the evaluated ``probability_cutoff`` and ``sliding_window_size``. The TensorFlow
Lite flatbuffer header and the 1 MiB cap are checked before anything is written,
since a model that fails them is rejected at upload time anyway.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

MODEL_MAX_BYTES = 1024 * 1024
MANIFEST_MAX_BYTES = 16 * 1024
TFLITE_MAGIC = b"TFL3"
DEFAULT_ESPHOME = "2024.7.0"
DEFAULT_ARENA = 22860
ENV_JARVIS_URL = "JARVIS_URL"
CUTOFF_MIN = 0.0001
CUTOFF_MAX = 0.9999


class PackageError(ValueError):
    pass


def cutoff_value(cutoff: float) -> float:
    """The evaluated cutoff, at most 4 decimals, strictly inside (0, 1).

    HomeHub's validator requires ``0 < cutoff < 1``, so rounding to 2 decimals
    turns 0.996 into 1.0 and 0.004 into 0.0. Keep 4 decimals and clamp toward
    the evaluated value instead of emitting an invalid manifest.
    """
    value = float(cutoff)
    if not 0.0 < value < 1.0:
        raise PackageError("probability_cutoff must be between 0 and 1")
    return min(max(round(value, 4), CUTOFF_MIN), CUTOFF_MAX)


def resolve_gateway_url(value: str | None = None) -> str:
    """The Jarvis gateway base URL: the argument, then ``JARVIS_URL``.

    The gateway is not on the alpaca box, so there is no usable default.
    """
    url = (value or os.getenv(ENV_JARVIS_URL) or "").strip()
    if not url:
        raise PackageError(
            "no Jarvis gateway URL: pass --gateway-url or set the JARVIS_URL environment variable"
        )
    return url.rstrip("/")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_tflite(path: str | Path) -> bool:
    data = Path(path).read_bytes()[:8]
    return len(data) >= 8 and data[4:8] == TFLITE_MAGIC


def build_manifest(
    model_id: str,
    model_name: str,
    cutoff: float,
    window: int,
    wake_word: str = "Hey Jarvis",
    author: str = "The household",
    website: str = "",
    tensor_arena_size: int = DEFAULT_ARENA,
    minimum_esphome_version: str = DEFAULT_ESPHOME,
    sha256: str = "",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not model_id or not model_id.replace("_", "").replace("-", "").isalnum():
        raise PackageError(f"model id {model_id!r} must be letters, digits, _ or -")
    if not model_name.endswith(".tflite") or "/" in model_name or "\\" in model_name:
        raise PackageError("model must be a plain *.tflite filename")
    if not 0.0 < float(cutoff) < 1.0:
        raise PackageError("probability_cutoff must be between 0 and 1")
    if not 1 <= int(window) <= 20:
        raise PackageError("sliding_window_size must be 1..20")
    manifest: dict[str, Any] = {
        "type": "micro",
        "wake_word": wake_word,
        "author": author,
        "model": model_name,
        "trained_languages": ["en"],
        "version": 2,
        "micro": {
            "probability_cutoff": cutoff_value(cutoff),
            "feature_step_size": 10,
            "sliding_window_size": int(window),
            "tensor_arena_size": int(tensor_arena_size),
            "minimum_esphome_version": minimum_esphome_version,
        },
    }
    if website:
        manifest["website"] = website
    homehub: dict[str, Any] = {"household": True, "sha256": sha256}
    if extra:
        homehub.update(extra)
    manifest["homehub"] = homehub
    encoded = json.dumps(manifest, indent=2, sort_keys=False).encode()
    if len(encoded) > MANIFEST_MAX_BYTES:
        raise PackageError(f"manifest is over {MANIFEST_MAX_BYTES} bytes")
    return manifest


def upload_curl(out_dir: str | Path, model_id: str, gateway: str | None = None) -> str:
    folder = Path(out_dir)
    base = resolve_gateway_url(gateway)
    return (
        f"curl -fsS -X POST {base}/api/homehub/wake-models/upload "
        '-H "Authorization: Bearer $JARVIS_TOKEN" '
        f"-F manifest=@{folder / (model_id + '.json')} "
        f"-F model=@{folder / (model_id + '.tflite')} "
        f"-F model_id={model_id}"
    )


def package_model(
    tflite: str | Path,
    out_dir: str | Path,
    model_id: str = "hey_jarvis_family",
    cutoff: float = 0.90,
    window: int = 4,
    wake_word: str = "Hey Jarvis",
    author: str = "The household",
    website: str = "",
    tensor_arena_size: int = DEFAULT_ARENA,
    minimum_esphome_version: str = DEFAULT_ESPHOME,
    gateway_url: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Copy the tflite, write the manifest and sha256, and return the upload command."""
    base = resolve_gateway_url(gateway_url)
    source = Path(tflite).expanduser()
    if not source.is_file():
        raise PackageError(f"no such tflite: {source}")
    if source.stat().st_size > MODEL_MAX_BYTES:
        raise PackageError(f"{source} is over HomeHub's {MODEL_MAX_BYTES} byte cap")
    if not is_tflite(source):
        raise PackageError(f"{source} is not a TensorFlow Lite flatbuffer (no TFL3 header)")
    folder = Path(out_dir).expanduser()
    folder.mkdir(parents=True, exist_ok=True)
    model_name = f"{model_id}.tflite"
    target = folder / model_name
    if target.resolve() != source.resolve():
        shutil.copy2(source, target)
    digest = sha256_file(target)
    manifest = build_manifest(
        model_id=model_id,
        model_name=model_name,
        cutoff=cutoff,
        window=window,
        wake_word=wake_word,
        author=author,
        website=website,
        tensor_arena_size=tensor_arena_size,
        minimum_esphome_version=minimum_esphome_version,
        sha256=digest,
        extra=extra,
    )
    manifest_path = folder / f"{model_id}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    digest_path = folder / f"{model_name}.sha256"
    digest_path.write_text(f"{digest}  {model_name}\n", encoding="utf-8")
    return {
        "model_id": model_id,
        "manifest": str(manifest_path),
        "model": str(target),
        "sha256": digest,
        "sha256_file": str(digest_path),
        "bytes": target.stat().st_size,
        "cutoff": manifest["micro"]["probability_cutoff"],
        "window": manifest["micro"]["sliding_window_size"],
        "upload_curl": upload_curl(folder, model_id, base),
    }
