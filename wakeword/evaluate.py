"""Evaluation: false accepts per hour, false rejects, and the ship verdict.

The device rule is reproduced exactly: a detection is the mean of the last
``sliding_window_size`` probabilities (one every 30 ms) at or above
``probability_cutoff``, and a further detection is ignored for one second after
a detection (the Echo's hold). Recall is reported per group - held-out TTS,
child-shifted, and the real family held-out takes - because averaging them
would hide the only number this project exists to improve.

The input is a scores JSON (produced by the pinned repo's streaming evaluator);
the maths here is pure and unit-tested on synthetic score streams. Baseline
``hey_jarvis`` numbers are passed in or measured from the official model; no
network access happens here.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

FRAME_S = 0.03
DEFAULT_WINDOW = 4
MAX_FA_PER_HOUR = 0.5
GROUPS = ("tts", "child_shifted", "family")


@dataclass(frozen=True)
class Detection:
    frame: int
    time_s: float
    mean: float


def _as_stream(value: Any) -> np.ndarray:
    """A probability stream from either a list or an object with ``probs``."""
    if isinstance(value, dict):
        value = value.get("probs") or value.get("probabilities") or []
    return np.asarray(value, dtype=np.float64).reshape(-1)


def moving_mean(probs: Iterable[float], window: int) -> np.ndarray:
    """The Echo's mean of the last ``window`` probabilities, aligned to the newest frame."""
    signal = np.asarray(list(probs) if not hasattr(probs, "__len__") else probs, dtype=np.float64)
    if window <= 0:
        raise ValueError("window must be positive")
    if signal.size < window:
        return np.array([], dtype=np.float64)
    cumulative = np.cumsum(np.insert(signal, 0, 0.0))
    return (cumulative[window:] - cumulative[:-window]) / float(window)


def detections(
    probs: Iterable[float],
    cutoff: float,
    window: int = DEFAULT_WINDOW,
    frame_s: float = FRAME_S,
    hold_s: float = 1.0,
) -> list[Detection]:
    """Every detection that passes the cutoff, with the one-second hold applied."""
    signal = _as_stream(probs)
    means = moving_mean(signal, window)
    held_until = -1
    hold_frames = math.ceil(hold_s / frame_s)
    found: list[Detection] = []
    for index, mean in enumerate(means):
        frame = index + window - 1
        if frame < held_until:
            continue
        if mean >= cutoff:
            found.append(Detection(frame=frame, time_s=round(frame * frame_s, 3), mean=round(float(mean), 4)))
            held_until = frame + hold_frames
    return found


def stream_hours(probs: Iterable[float], frame_s: float = FRAME_S) -> float:
    signal = _as_stream(probs)
    return signal.size * frame_s / 3600.0


def false_accepts_per_hour(
    probs: Iterable[float],
    cutoff: float,
    window: int = DEFAULT_WINDOW,
    hours: float | None = None,
    frame_s: float = FRAME_S,
    hold_s: float = 1.0,
) -> float:
    signal = _as_stream(probs)
    duration = stream_hours(signal, frame_s) if hours is None else float(hours)
    if duration <= 0:
        return 0.0
    return len(detections(signal, cutoff, window, frame_s, hold_s)) / duration


def clip_detected(
    probs: Iterable[float],
    cutoff: float,
    window: int = DEFAULT_WINDOW,
    frame_s: float = FRAME_S,
    hold_s: float = 1.0,
) -> bool:
    return bool(detections(probs, cutoff, window, frame_s, hold_s))


def _clip_list(value: Any) -> list[Any]:
    if isinstance(value, dict):
        value = value.get("clips") or value.get("streams") or []
    return list(value or [])


def _ambient(value: Any) -> tuple[list[np.ndarray], float]:
    """Ambient streams and their total hours, from a list or a {streams,hours} object."""
    if isinstance(value, dict):
        streams = [_as_stream(item) for item in _clip_list(value.get("streams") or value.get("clips"))]
        hours = value.get("hours")
        total = float(hours) if hours is not None else sum(stream_hours(s) for s in streams)
        return streams, total
    streams = [_as_stream(item) for item in (value or [])]
    return streams, sum(stream_hours(s) for s in streams)


def cutoff_table(
    ambient: Any,
    positives: dict[str, Any],
    cutoffs: Sequence[float] | None = None,
    window: int = DEFAULT_WINDOW,
    frame_s: float = FRAME_S,
    hold_s: float = 1.0,
) -> list[dict[str, Any]]:
    """FA/h and per-group false reject rates at each cutoff."""
    streams, hours = _ambient(ambient)
    groups = {name: _clip_list(positives.get(name)) for name in GROUPS}
    candidates = list(cutoffs or np.round(np.arange(0.50, 1.0, 0.01), 2))
    rows: list[dict[str, Any]] = []
    for cutoff in candidates:
        accepts = sum(len(detections(stream, cutoff, window, frame_s, hold_s)) for stream in streams)
        fa_per_hour = accepts / hours if hours > 0 else 0.0
        row: dict[str, Any] = {
            "cutoff": round(float(cutoff), 2),
            "window": int(window),
            "false_accepts": accepts,
            "ambient_hours": round(hours, 3),
            "false_accepts_per_hour": round(fa_per_hour, 4),
        }
        for name in GROUPS:
            clips = groups[name]
            missed = sum(1 for clip in clips if not clip_detected(clip, cutoff, window, frame_s, hold_s))
            row[f"clips_{name}"] = len(clips)
            row[f"false_rejects_{name}"] = missed
            row[f"false_reject_rate_{name}"] = round(missed / len(clips), 4) if clips else None
            row[f"recall_{name}"] = round(1.0 - missed / len(clips), 4) if clips else None
        rows.append(row)
    return rows


def choose_cutoff(rows: Sequence[dict[str, Any]], max_fa_per_hour: float = MAX_FA_PER_HOUR) -> dict[str, Any]:
    """The lowest cutoff that stays within the FA gate (which maximises recall)."""
    allowed = [row for row in rows if row["false_accepts_per_hour"] <= max_fa_per_hour]
    if allowed:
        return min(allowed, key=lambda row: row["cutoff"])
    return min(rows, key=lambda row: (row["false_accepts_per_hour"], -row["cutoff"]))


def verdict(
    selected: dict[str, Any],
    baseline: dict[str, Any] | None,
    max_fa_per_hour: float = MAX_FA_PER_HOUR,
) -> dict[str, Any]:
    """Ship only when children are heard better than the baseline, more cheaply."""
    reasons: list[str] = []
    ship = True
    if selected["false_accepts_per_hour"] > max_fa_per_hour:
        ship = False
        reasons.append(
            f"false accepts {selected['false_accepts_per_hour']:.2f}/h exceed the {max_fa_per_hour:.2f}/h gate"
        )
    if not baseline:
        ship = False
        reasons.append("no hey_jarvis baseline was supplied, so the child-recall comparison cannot be made")
        return {"ship": False, "reasons": reasons, "gate": "child recall beats hey_jarvis at Most sensitive"}
    child_recall = selected.get("recall_child_shifted")
    family_recall = selected.get("recall_family")
    baseline_child = baseline.get("child_recall")
    if baseline_child is None:
        ship = False
        reasons.append("the baseline has no child_recall")
        return {"ship": False, "reasons": reasons, "gate": "child recall beats hey_jarvis at Most sensitive"}
    if child_recall is None:
        ship = False
        reasons.append("no child-shifted held-out clips were evaluated")
    elif float(child_recall) <= float(baseline_child):
        ship = False
        reasons.append(
            f"child-shifted recall {float(child_recall):.3f} does not beat the baseline {float(baseline_child):.3f}"
        )
    else:
        reasons.append(
            f"child-shifted recall {float(child_recall):.3f} beats the baseline {float(baseline_child):.3f}"
        )
    baseline_fa = baseline.get("false_accepts_per_hour")
    if baseline_fa is not None and selected["false_accepts_per_hour"] >= float(baseline_fa):
        ship = False
        reasons.append(
            f"false accepts {selected['false_accepts_per_hour']:.2f}/h are not below the baseline "
            f"{float(baseline_fa):.2f}/h"
        )
    if family_recall is not None:
        reasons.append(f"real held-out family recall {float(family_recall):.3f}")
    return {
        "ship": bool(ship),
        "reasons": reasons,
        "gate": "child recall beats hey_jarvis at Most sensitive with fewer false accepts",
        "baseline": baseline,
        "selected_cutoff": selected.get("cutoff"),
        "selected_window": selected.get("window"),
    }


def evaluate(scores: dict[str, Any], cutoffs: Sequence[float] | None = None) -> dict[str, Any]:
    """Build the full report from a scores document."""
    positives = scores.get("positives") or {}
    rows = cutoff_table(
        scores.get("ambient") or [],
        positives,
        cutoffs=cutoffs,
        window=int(scores.get("window") or DEFAULT_WINDOW),
        frame_s=float(scores.get("frame_s") or FRAME_S),
        hold_s=float(scores.get("hold_s") or 1.0),
    )
    max_fa = float(scores.get("max_false_accepts_per_hour") or MAX_FA_PER_HOUR)
    selected = choose_cutoff(rows, max_fa)
    baseline = scores.get("baseline")
    return {
        "frame_s": float(scores.get("frame_s") or FRAME_S),
        "hold_s": float(scores.get("hold_s") or 1.0),
        "max_false_accepts_per_hour": max_fa,
        "cutoff_table": rows,
        "selected": selected,
        "false_reject_rates": {
            name: selected.get(f"false_reject_rate_{name}") for name in GROUPS
        },
        "recall": {name: selected.get(f"recall_{name}") for name in GROUPS},
        "verdict": verdict(selected, baseline, max_fa),
    }


def write_report(report: dict[str, Any], path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return target


def format_table(rows: Sequence[dict[str, Any]]) -> str:
    """A plain text table, ASCII only."""
    header = f"{'cutoff':>7} {'FA/h':>8} {'FR tts':>8} {'FR child':>9} {'FR family':>10}"
    lines = [header, "-" * len(header)]
    def _pct(row: dict[str, Any], key: str) -> str:
        value = row.get(key)
        return "n/a" if value is None else f"{value * 100:6.1f}%"

    for row in rows:
        lines.append(
            f"{row['cutoff']:7.2f} {row['false_accepts_per_hour']:8.3f} "
            f"{_pct(row, 'false_reject_rate_tts'):>8} {_pct(row, 'false_reject_rate_child_shifted'):>9} "
            f"{_pct(row, 'false_reject_rate_family'):>10}"
        )
    return "\n".join(lines)
