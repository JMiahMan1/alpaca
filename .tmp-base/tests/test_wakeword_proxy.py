"""Reversible home-model pause: exact restore, double pause, no-op resume."""

from __future__ import annotations

import pytest

from wakeword.proxy import (
    ProxyStateError,
    home_model_status,
    pause_home_model,
    resume_home_model,
)


def test_pause_then_resume_restores_the_line_byte_for_byte(tmp_path) -> None:
    env = tmp_path / ".env"
    original = (
        b"TZ=Europe/London\n"
        b"PROXY_HOME_MODEL=house-chat:q4_k_m\n"
        b"PROXY_HOME_MODEL_RETURN_S=60\n"
    )
    env.write_bytes(original)
    paused = pause_home_model(env)
    assert paused["saved"] == "PROXY_HOME_MODEL=house-chat:q4_k_m\n"
    assert "PROXY_HOME_MODEL=\n" in env.read_text()
    assert (tmp_path / ".env.wakeword-paused").is_file()
    resumed = resume_home_model(env)
    assert resumed["resumed"] is True
    assert env.read_bytes() == original
    assert not (tmp_path / ".env.wakeword-paused").exists()


def test_pause_twice_is_refused_and_keeps_the_first_state(tmp_path) -> None:
    env = tmp_path / ".env"
    env.write_text("PROXY_HOME_MODEL=first:q4\n", encoding="utf-8")
    pause_home_model(env)
    state = tmp_path / ".env.wakeword-paused"
    saved = state.read_bytes()
    with pytest.raises(ProxyStateError, match="already paused"):
        pause_home_model(env)
    assert state.read_bytes() == saved


def test_resume_without_a_pause_is_a_no_op(tmp_path) -> None:
    env = tmp_path / ".env"
    original = b"PROXY_HOME_MODEL=keep:q4\n"
    env.write_bytes(original)
    result = resume_home_model(env)
    assert result["resumed"] is False
    assert "nothing to restore" in result["message"]
    assert env.read_bytes() == original


def test_pause_restores_a_file_that_had_no_home_model_line(tmp_path) -> None:
    env = tmp_path / ".env"
    env.write_text("TZ=UTC\n", encoding="utf-8")
    pause_home_model(env)
    assert env.read_text() == "TZ=UTC\nPROXY_HOME_MODEL=\n"
    resume_home_model(env)
    assert env.read_text() == "TZ=UTC\n"


def test_status_reports_the_pause_and_the_saved_line(tmp_path) -> None:
    env = tmp_path / ".env"
    env.write_text("PROXY_HOME_MODEL=keep:q4\n", encoding="utf-8")
    before = home_model_status(env)
    assert before["paused"] is False
    assert before["current"] == "keep:q4"
    assert before["saved"] is None
    pause_home_model(env)
    after = home_model_status(env)
    assert after["paused"] is True
    assert after["current"] == ""
    assert after["saved"] == "PROXY_HOME_MODEL=keep:q4\n"
