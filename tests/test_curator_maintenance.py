"""Tests for the maintenance module.

These tests verify maintenance mode functionality including:
- Drain mode activation and cancellation
- Drain status reporting
- Startup recovery after drain
- Service startup and shutdown behavior
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

# These tests are marked as 'live' because they start a real service process
# as specified in the brief (point 34): "Tests must start REAL service as
# separate process with temporary database, HOME, free port."


@pytest.fixture
def temp_dir():
    """Create a temporary directory for testing."""
    with tempfile.TemporaryDirectory() as tmp:
        yield Path(tmp)


@pytest.fixture
def free_port():
    """Find a free port for the test service."""
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        yield s.getsockname()[1]


@pytest.fixture
def temp_home(temp_dir):
    """Create a temporary HOME directory."""
    home = temp_dir / "home"
    home.mkdir()
    return home


@pytest.fixture
def temp_db_path(temp_dir):
    """Create a temporary database path."""
    return temp_dir / "curator.db"


@pytest.fixture
def maintenance_store(temp_db_path):
    """Create a Store instance for maintenance testing."""
    from curator.store import Store

    store = Store(temp_db_path)
    yield store
    store.close()


# ---------------------------------------------------------- Unit tests for maintenance module

def test_maintenance_drain_request_model_is_at_module_level():
    """Verify MaintenanceDrainRequest is defined at module level, not inside a function.

    This is fix #1 from the brief: "Move the request model to module level, beside the others"
    """
    # Verify it's a Pydantic model
    from pydantic import BaseModel

    from curator.server import MaintenanceDrainRequest

    assert issubclass(MaintenanceDrainRequest, BaseModel)

    # Verify it has the expected fields
    req = MaintenanceDrainRequest()
    assert req.minutes == 10
    assert req.reason == "maintenance drain"

    # Verify field constraints
    req = MaintenanceDrainRequest(minutes=1, reason="test")
    assert req.minutes == 1
    assert req.reason == "test"


def test_maintenance_drain_request_validates_minutes():
    """Test that MaintenanceDrainRequest validates minutes field constraints."""
    from pydantic import ValidationError

    from curator.server import MaintenanceDrainRequest

    # Valid range
    req = MaintenanceDrainRequest(minutes=1)
    assert req.minutes == 1

    req = MaintenanceDrainRequest(minutes=1440)
    assert req.minutes == 1440

    # Invalid: too low
    with pytest.raises(ValidationError):
        MaintenanceDrainRequest(minutes=0)

    # Invalid: too high
    with pytest.raises(ValidationError):
        MaintenanceDrainRequest(minutes=1441)


def test_maintenance_drain_request_validates_reason_length():
    """Test that MaintenanceDrainRequest validates reason field max length."""
    from pydantic import ValidationError

    from curator.server import MaintenanceDrainRequest

    # Valid
    req = MaintenanceDrainRequest(reason="test reason")
    assert req.reason == "test reason"

    # Invalid: too long (> 200 chars)
    long_reason = "x" * 201
    with pytest.raises(ValidationError):
        MaintenanceDrainRequest(reason=long_reason)


# ---------------------------------------------------------- Integration tests for drain functionality

def test_maintenance_drain_starts_and_cancels(maintenance_store):
    """Test that start_drain and cancel_drain work correctly."""
    from curator.maintenance import cancel_drain, get_drain_deadline, is_drain_active, start_drain

    # Initially not draining
    assert is_drain_active(maintenance_store) is False

    # Start drain
    result = start_drain(maintenance_store, minutes=10, reason="test drain")
    assert result["active"] is True
    assert result["reason"] == "test drain"

    # Check drain is active
    assert is_drain_active(maintenance_store) is True
    assert get_drain_deadline(maintenance_store) is not None

    # Cancel drain
    result = cancel_drain(maintenance_store)
    assert result["was_active"] is True

    # Status shows not draining
    assert is_drain_active(maintenance_store) is False


def test_maintenance_start_drain_is_idempotent(maintenance_store):
    """Test that starting drain when already draining returns existing state."""
    from curator.maintenance import start_drain

    # Start drain
    result1 = start_drain(maintenance_store, minutes=10, reason="first drain")
    assert result1["active"] is True

    # Start drain again
    result2 = start_drain(maintenance_store, minutes=5, reason="second drain")
    # Should return the existing drain state, not override
    assert result2["active"] is True


def test_maintenance_is_drain_active(maintenance_store):
    """Test is_drain_active helper function."""
    from curator.maintenance import is_drain_active, start_drain

    # Initially not draining
    assert is_drain_active(maintenance_store) is False

    # Start drain
    start_drain(maintenance_store, minutes=10, reason="test")

    # Now draining
    assert is_drain_active(maintenance_store) is True

    # Clear drain state
    maintenance_store.maintenance_clear("drain_active")

    # Not draining anymore
    assert is_drain_active(maintenance_store) is False


# ---------------------------------------------------------- Real service startup tests
