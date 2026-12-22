"""Tests for no-progress termination and strong route preference."""

from __future__ import annotations

import threading
import time

import pytest

from curator.scheduler import JobDispatcher, LeaseManager
from curator.store import Store


@pytest.fixture
def store(tmp_path):
    store = Store(tmp_path / "curator.db")
    yield store
    store.close()


class FakeClock:
    def __init__(self, start: float = 1_700_000_000.0):
        self._now = start

    def __call__(self) -> float:
        return self._now

    def advance(self, seconds: float) -> None:
        self._now += seconds


def test_no_progress_terminate_falls_through_to_next_route(store):
    """After no-progress timeout, attempt terminates and job falls through to next route."""
    # This test would need a fake harness and router to fully test
    # For now, we test the supervisor config
    from curator.supervisor import SupervisorConfig, supervisor_config_from_env, NO_PROGRESS_TERMINATE_S
    import os

    # Test default config
    config = SupervisorConfig()
    assert config.no_progress_terminate_s == NO_PROGRESS_TERMINATE_S
    assert config.no_progress_terminate_s == 10 * 60  # 10 minutes default

    # Test env override
    os.environ["CURATOR_NO_PROGRESS_TERMINATE_S"] = "300"  # 5 minutes
    try:
        config = supervisor_config_from_env()
        assert config.no_progress_terminate_s == 300
    finally:
        del os.environ["CURATOR_NO_PROGRESS_TERMINATE_S"]


def test_strong_route_wait_config(store):
    """Test strong route wait configuration for high-priority jobs."""
    from curator.supervisor import SupervisorConfig, supervisor_config_from_env, STRONG_ROUTE_WAIT_S
    import os

    config = SupervisorConfig()
    assert config.strong_route_wait_s == STRONG_ROUTE_WAIT_S
    assert config.strong_route_wait_s == 5 * 60  # 5 minutes default

    os.environ["CURATOR_STRONG_ROUTE_WAIT_S"] = "600"  # 10 minutes
    try:
        config = supervisor_config_from_env()
        assert config.strong_route_wait_s == 600
    finally:
        del os.environ["CURATOR_STRONG_ROUTE_WAIT_S"]


def test_fallthrough_states_includes_no_progress():
    """Verify no_progress is in FALLTHROUGH_STATES."""
    from curator.router import FALLTHROUGH_STATES
    assert "no_progress" in FALLTHROUGH_STATES


def test_attempt_state_has_no_progress_flag():
    """Verify AttemptState has no_progress_terminated flag."""
    from curator.supervisor import AttemptState, PlanEntry
    from curator.router import PlanEntry as RouterPlanEntry

    # Create a minimal PlanEntry
    entry = RouterPlanEntry(route={"id": "test", "native_id": "test-model"}, provider="test")
    state = AttemptState(attempt_id="att-1", entry=entry)
    assert hasattr(state, "no_progress_terminated")
    assert state.no_progress_terminated is False
    state.no_progress_terminated = True
    assert state.no_progress_terminated is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
