"""Near-phrase negatives and microWakeWord's pre-generated negative features.

The near phrases are the ones the plan names: words a household might say that
must *not* wake the device. They are synthesised through the same TTS path as
the positives, with deterministic child shifts available, so a hard negative
sounds as close to a real miss as possible.

The Hugging Face download is a separate, explicit run. Tests never touch the
network, and ``--dry-run`` prints exactly what would be fetched.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

from wakeword.tts import KOKORO_VOICES, SPEEDS, Variant, plan_variants

NEAR_PHRASES: tuple[str, ...] = (
    "Hey Charles",
    "Harvest",
    "Jars",
    "Hey Jordan",
    "Garvis",
)

#: The official models train on these negative sets from the dataset repo.
NEGATIVE_REPO = "kahrendt/microwakeword"
NEGATIVE_PATTERNS: tuple[str, ...] = (
    "features_m16/*",
    "negative_datasets/*",
    "validation_set/*",
)


def near_phrase_variants(
    phrases: Sequence[str] | None = None,
    voices: Iterable[str] | None = None,
    speeds: Iterable[float] | None = None,
) -> list[Variant]:
    """A stable plan for the near phrases (same TTS shape as the positives)."""
    return plan_variants(
        voices=list(voices or KOKORO_VOICES),
        texts=tuple(phrases or NEAR_PHRASES),
        speeds=tuple(speeds or SPEEDS),
    )


def negative_feature_plan(dest: str | Path) -> dict[str, Any]:
    """What a real download would bring, without touching the network."""
    return {
        "repo_id": NEGATIVE_REPO,
        "destination": str(Path(dest).expanduser()),
        "allow_patterns": list(NEGATIVE_PATTERNS),
        "note": (
            "pre-generated 40-bin/10 ms features used by the official models; "
            "download once, only from the training box, when --download is passed"
        ),
    }


def download_negative_features(
    dest: str | Path,
    repo_id: str = NEGATIVE_REPO,
    patterns: Iterable[str] = NEGATIVE_PATTERNS,
    dry_run: bool = False,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Fetch the dataset snapshot with ``huggingface_hub`` (explicit runs only)."""
    target = Path(dest).expanduser()
    plan = negative_feature_plan(target)
    plan["repo_id"] = repo_id
    plan["allow_patterns"] = list(patterns)
    if dry_run:
        log(
            f"would download {repo_id} patterns {list(patterns)} into {target} "
            "(requires huggingface_hub; nothing is fetched now)"
        )
        plan["dry_run"] = True
        return plan
    try:
        from huggingface_hub import snapshot_download
    except Exception as exc:  # pragma: no cover - only the live training box installs it
        raise RuntimeError(
            "huggingface_hub is not installed; install it on the training box with "
            "'pip install huggingface_hub' and rerun, or copy the dataset manually"
        ) from exc
    target.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(target),
        allow_patterns=list(patterns),
    )
    plan["downloaded_to"] = str(path)
    log(f"downloaded negative features into {path}")
    return plan


def write_negative_plan(path: str | Path, dest: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(negative_feature_plan(dest), indent=2, sort_keys=True), encoding="utf-8")
    return target
