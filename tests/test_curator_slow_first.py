"""Slow first word detection tests for the curator supervisor."""
from __future__ import annotations

from typing import Any

import pytest

from tests.curator_fakes import Clock
from curator.supervisor import (
    first_word_wait_s,
    steps_slow_first_word,
    SLOW_FIRST_WORD_S,
)


def test_first_word_wait_s_with_first_token() -> None:
    """Test first_word_wait_s when firstToken is present."""
    now = 10000.0
    msg = {"type": "assistant", "time": {"created": 0.0, "firstToken": 15000.0}}
    # Wait = (firstToken - created) / 1000 = (15000 - 0) / 1000 = 15s
    assert first_word_wait_s(msg, now) == 15.0


def test_first_word_wait_s_without_first_token() -> None:
    """Test first_word_wait_s when firstToken is absent (still waiting)."""
    now = 10000.0
    msg = {"type": "assistant", "time": {"created": 5000.0}}  # created at 5s
    # Wait = now - created_s = 10000 - 5 = 9995s
    result = first_word_wait_s(msg, now)
    assert result == 9995.0


def test_first_word_wait_s_no_time_data() -> None:
    """Test first_word_wait_s with no time data."""
    now = 10000.0
    assert first_word_wait_s(None, now) == 0.0
    assert first_word_wait_s({}, now) == 0.0


def test_steps_slow_first_word_two_slow() -> None:
    """Test steps_slow_first_word with two slow steps exceeding threshold."""
    now = 10000.0
    threshold = 90  # 90 seconds
    # Two steps each waited 100s (firstToken at created - 100000ms)
    messages = [
        {"type": "user", "text": "test"},
        {"type": "assistant", "time": {"created": 0.0, "firstToken": 100000.0}},  # wait 100s
        {"type": "user", "text": "continue"},
        {"type": "assistant", "time": {"created": 5000.0, "firstToken": 105000.0}},  # wait 100s
    ]
    count, wait1, wait2 = steps_slow_first_word(messages, now, threshold)
    assert count == 2  # Both exceed 90s threshold
    assert wait1 == 100.0
    assert wait2 == 100.0


def test_steps_slow_first_word_one_slow() -> None:
    """Test steps_slow_first_word with only one slow step."""
    now = 10000.0
    threshold = 90
    messages = [
        {"type": "user", "text": "test"},
        {"type": "assistant", "time": {"created": 0.0, "firstToken": 100000.0}},  # wait 100s
        {"type": "user", "text": "continue"},
        {"type": "assistant", "time": {"created": 5000.0, "firstToken": 8000.0}},  # wait only 3s
    ]
    count, wait1, wait2 = steps_slow_first_word(messages, now, threshold)
    assert count == 1  # Only first step exceeds 90s


def test_steps_slow_first_word_few_steps() -> None:
    """Test steps_slow_first_word with fewer than 2 assistant steps."""
    now = 10000.0
    threshold = 90
    messages = [
        {"type": "assistant", "time": {"created": 0.0, "firstToken": 200000.0}},  # wait 200s
    ]
    count, wait1, wait2 = steps_slow_first_word(messages, now, threshold)
    assert count == 0  # Fewer than 2 steps


def test_steps_slow_first_word_no_assistant() -> None:
    """Test steps_slow_first_word with no assistant messages."""
    now = 10000.0
    threshold = 90
    messages = [
        {"type": "user", "text": "test"},
        {"type": "user", "text": "more user"},
    ]
    count, wait1, wait2 = steps_slow_first_word(messages, now, threshold)
    assert count == 0  # No assistant steps
