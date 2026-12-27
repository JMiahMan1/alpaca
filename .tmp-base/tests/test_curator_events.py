"""Structured event lines: the type is always the first key on the wire.

A reader, human or script, prefix-matches ``{"event"`` without parsing the
JSON first, so the line must never be reordered by a sorted payload key such
as ``base_sha`` or ``created_at``.
"""

from __future__ import annotations

import json

from curator.events import event_line, event_payload


def test_the_event_type_is_the_first_key_on_the_wire():
    line = event_line("JOB_STARTED", {"worktree": "/wt", "base_sha": "abc123", "kind": "backend_agentic"})
    assert line.startswith('{"event": "JOB_STARTED"')
    assert list(json.loads(line))[:3] == ["event", "base_sha", "kind"]


def test_extra_fields_follow_the_payload():
    fields = event_payload("DONE", {"native_id": "qwen3-30b--q4_k_m"}, job_id="job_1", sequence=4)
    assert next(iter(fields)) == "event"
    assert list(fields)[-2:] == ["job_id", "sequence"]


def test_lines_are_stable_and_parseable_without_a_payload():
    assert event_line("SELECTION", {"ranked": ["a"], "excluded": []}) == event_line(
        "SELECTION", {"excluded": [], "ranked": ["a"]}
    )
    assert event_line("HEARTBEAT") == '{"event": "HEARTBEAT"}'
