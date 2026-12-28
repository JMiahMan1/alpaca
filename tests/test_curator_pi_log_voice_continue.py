"""Tests for Pi RPC log compaction, local voice preemption classification, and /continue checklist scoping."""

from __future__ import annotations

import json

from curator._brief_utils import count_numbered_points, extract_numbered_points
from curator.pi_rpc import _format_log_row
from curator.probes import classify_output
from curator.self_recovery import CONTINUE_MARK


def test_format_log_row_compacts_message_update_and_state_responses():
    huge_text = "x" * 20_000
    update = {
        "type": "message_update",
        "message": {"role": "assistant", "content": [{"type": "text", "text": huge_text}]},
        "assistantMessageEvent": {
            "type": "text_delta",
            "contentIndex": 0,
            "delta": "hello",
            "partial": {"role": "assistant", "content": [{"type": "text", "text": huge_text}]},
        },
    }
    raw = json.dumps(update)
    compacted = _format_log_row(update, raw)
    assert "message_update" in compacted
    assert "hello" in compacted
    assert len(compacted) < 300
    assert huge_text[:200] not in compacted

    state_resp = {
        "id": "curator-1",
        "type": "response",
        "command": "get_state",
        "success": True,
        "data": {"model": {"id": "m", "blob": huge_text}},
    }
    compacted_state = _format_log_row(state_resp, json.dumps(state_resp))
    assert "get_state" in compacted_state
    assert len(compacted_state) < 200
    assert huge_text[:200] not in compacted_state

    # Non-noisy events pass through verbatim.
    end_ev = {"type": "message_end", "message": {"role": "assistant", "stopReason": "error", "errorMessage": "boom"}}
    end_raw = json.dumps(end_ev)
    assert _format_log_row(end_ev, end_raw) == end_raw


def test_voice_preemption_and_no_llama_server_classify_as_capacity_limited():
    voice = classify_output("! retrying (attempt 2): Interrupted for a voice request; retry later.", returncode=1)
    assert voice.state == "capacity_limited"

    no_server = classify_output("! retrying (attempt 3): No llama-server available", returncode=1)
    assert no_server.state == "capacity_limited"


def test_continue_brief_numbered_human_instructions_supersede_old_points(tmp_path):
    brief = tmp_path / "continue.md"
    brief.write_text(
        "\n".join(
            [
                "# AI fixup brief",
                "",
                "1. Old contradictory point A",
                "2. Old contradictory point B",
                "3. Old contradictory point C",
                "",
                CONTINUE_MARK,
                "",
                "## Fix it, keep the work: what to correct",
                "",
                "Extra instructions from the person who sent it back:",
                "1. Keep the E2E-passing layout fixes",
                "2. Run all checks and commit",
                "",
                "Commits so far (kept, not thrown away):",
                "abc1234 prior commit",
            ]
        ),
        encoding="utf-8",
    )
    assert extract_numbered_points(str(brief)) == [
        "Keep the E2E-passing layout fixes",
        "Run all checks and commit",
    ]
    assert count_numbered_points(str(brief)) == 2


def test_continue_brief_without_numbered_human_instructions_keeps_original_points(tmp_path):
    brief = tmp_path / "continue_prose.md"
    brief.write_text(
        "\n".join(
            [
                "# Original task",
                "",
                "1. First requirement",
                "2. Second requirement",
                "",
                CONTINUE_MARK,
                "",
                "## Fix it, keep the work: what to correct",
                "",
                "Extra instructions from the person who sent it back:",
                "Please finish cleanly and re-run pytest.",
                "",
                "Commits so far (kept, not thrown away):",
                "abc1234 prior commit",
            ]
        ),
        encoding="utf-8",
    )
    assert extract_numbered_points(str(brief)) == ["First requirement", "Second requirement"]
    assert count_numbered_points(str(brief)) == 2
