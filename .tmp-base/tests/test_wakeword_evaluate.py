"""Evaluation maths: window mean, one-second hold, FA/h, cutoff choice, verdict."""

from __future__ import annotations

import itertools

import numpy as np

from wakeword.evaluate import (
    MAX_FA_PER_HOUR,
    choose_cutoff,
    clip_detected,
    cutoff_table,
    detections,
    evaluate,
    false_accepts_per_hour,
    moving_mean,
    verdict,
)


def test_moving_mean_aligns_to_newest_frame() -> None:
    means = moving_mean([1.0, 0.0, 0.0, 1.0], window=2)
    assert list(means) == [0.5, 0.0, 0.5]
    assert moving_mean([1.0], window=2).size == 0


def test_hold_suppresses_detections_for_one_second() -> None:
    probs = [0.99] * 400
    found = detections(probs, cutoff=0.90, window=4, frame_s=0.03, hold_s=1.0)
    assert len(found) >= 3
    gaps = [later.time_s - earlier.time_s for earlier, later in itertools.pairwise(found)]
    assert all(gap >= 1.0 for gap in gaps)


def test_a_short_burst_counts_once() -> None:
    probs = np.zeros(100)
    probs[40:44] = 0.99
    found = detections(probs, cutoff=0.90, window=4, frame_s=0.03, hold_s=1.0)
    assert len(found) == 1


def test_false_accepts_per_hour_uses_the_given_hours() -> None:
    probs = np.zeros(5000)
    probs[2000:2004] = 0.99
    rate = false_accepts_per_hour(probs, 0.90, window=4, hours=2.0, frame_s=0.03)
    assert rate == 0.5
    assert false_accepts_per_hour(np.zeros(100), 0.50, hours=1.0) == 0.0


def test_clip_detected_requires_the_window_to_fill() -> None:
    assert clip_detected([0.99] * 4, cutoff=0.90, window=4) is True
    assert clip_detected([0.99, 0.99, 0.0, 0.0], cutoff=0.90, window=4) is False


def test_cutoff_table_and_choice_follow_the_fa_gate() -> None:
    ambient = [np.zeros(3000), np.zeros(3000)]
    positive = np.array([0.95] * 10)
    assert len(positive) == 10
    positives = {
        "tts": [list(positive), list(positive)],
        "child_shifted": [list(positive)],
        "family": [],
    }
    rows = cutoff_table(ambient, positives, cutoffs=[0.50, 0.80, 0.90, 0.96])
    selected = choose_cutoff(rows, max_fa_per_hour=0.5)
    # No ambient detections, so the lowest cutoff wins: it has the most recall.
    assert selected["cutoff"] == 0.50
    assert selected["recall_tts"] == 1.0
    assert selected["recall_child_shifted"] == 1.0
    assert selected["false_reject_rate_family"] is None


def test_verdict_ships_only_when_children_are_heard_better_and_cheaper() -> None:
    selected = {
        "cutoff": 0.90,
        "window": 4,
        "false_accepts_per_hour": 0.30,
        "recall_child_shifted": 0.90,
        "recall_family": 0.80,
    }
    baseline = {"cutoff": 0.91, "window": 4, "child_recall": 0.60, "false_accepts_per_hour": 0.40}
    result = verdict(selected, baseline)
    assert result["ship"] is True

    worse_recall = dict(selected, recall_child_shifted=0.50)
    assert verdict(worse_recall, baseline)["ship"] is False

    worse_fa = dict(selected, false_accepts_per_hour=0.60)
    assert verdict(worse_fa, baseline)["ship"] is False

    assert verdict(selected, None)["ship"] is False


def test_full_report_contains_all_groups_and_a_cutoff_table() -> None:
    scores = {
        "window": 4,
        "ambient": {"streams": [[0.0] * 3000], "hours": 24.0},
        "positives": {
            "tts": [[0.95] * 8],
            "child_shifted": [[0.93] * 8],
            "family": [[0.92] * 8],
        },
        "baseline": {"child_recall": 0.5, "false_accepts_per_hour": 0.5},
    }
    report = evaluate(scores)
    assert report["selected"]["false_accepts_per_hour"] <= MAX_FA_PER_HOUR
    assert set(report["false_reject_rates"]) == {"tts", "child_shifted", "family"}
    assert report["verdict"]["ship"] is True
    assert report["cutoff_table"]
