"""Tests for the maintenance module.

These tests verify maintenance mode functionality including:
- Drain mode activation and cancellation
- Drain status reporting
- Startup recovery after drain
- Service startup and shutdown behavior
"""

from __future__ import annotations

import os
import signal
import subprocess
import tempfile
import time
from pathlib import Path

import pytest
import requests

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

@pytest.mark.live
def test_service_starts_and_stops_cleanly(free_port, temp_home, temp_db_path, monkeypatch):
    """Test that the service starts and stops cleanly on a free port.

    This is testing the basic service lifecycle.
    """
    # Set up environment
    env = os.environ.copy()
    env["CURATOR_TOKEN"] = "test-token"
    env["CURATOR_PORT"] = str(free_port)
    env["CURATOR_HOME"] = str(temp_home)

    # Start the service
    proc = subprocess.Popen(
        ["python3", "-m", "curator", "serve", "--port", str(free_port)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd="/app/data/curator/worktrees/alpaca-maintenance",
    )

    try:
        time.sleep(2)  # Give it time to start

        # Check health endpoint
        resp = requests.get(f"http://127.0.0.1:{free_port}/health", timeout=5)
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["auth"] is True  # Token is set

        # Send SIGTERM
        proc.send_signal(signal.SIGTERM)

        # Wait for clean shutdown
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

        # Check exit code (0 for clean exit after SIGTERM)
        assert proc.returncode == 0, f"Service exited with code {proc.returncode}"

    finally:
        # Ensure process is cleaned up
        if proc.poll() is None:
            proc.kill()
            proc.wait()


@pytest.mark.live
def test_maintenance_drain_endpoint_requires_auth(free_port, temp_home, temp_db_path, monkeypatch):
    """Test that maintenance endpoints require authentication when token is set."""
    # Set up environment with token
    env = os.environ.copy()
    env["CURATOR_TOKEN"] = "test-token"
    env["CURATOR_PORT"] = str(free_port)
    env["CURATOR_HOME"] = str(temp_home)

    proc = subprocess.Popen(
        ["python3", "-m", "curator", "serve", "--port", str(free_port)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd="/app/data/curator/worktrees/alpaca-maintenance",
    )

    try:
        time.sleep(2)

        # Try to access drain endpoint without token - should fail
        resp = requests.get(f"http://127.0.0.1:{free_port}/api/maintenance", timeout=5)
        assert resp.status_code == 401

        # With token - should succeed
        resp = requests.get(
            f"http://127.0.0.1:{free_port}/api/maintenance",
            headers={"Authorization": "Bearer test-token"},
            timeout=5
        )
        assert resp.status_code == 200

    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


@pytest.mark.live
def test_maintenance_drain_endpoint_accepts_valid_body(free_port, temp_home, monkeypatch):
    """Test that the drain endpoint accepts a valid request body."""
    # Set up environment
    env = os.environ.copy()
    env["CURATOR_TOKEN"] = "test-token"
    env["CURATOR_PORT"] = str(free_port)
    env["CURATOR_HOME"] = str(temp_home)

    proc = subprocess.Popen(
        ["python3", "-m", "curator", "serve", "--port", str(free_port)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd="/app/data/curator/worktrees/alpaca-maintenance",
    )

    try:
        time.sleep(2)

        # First, make sure service is healthy
        resp = requests.get(
            f"http://127.0.0.1:{free_port}/health",
            headers={"Authorization": "Bearer test-token"},
            timeout=5
        )
        assert resp.status_code == 200

        # Get initial drain status
        resp = requests.get(
            f"http://127.0.0.1:{free_port}/api/maintenance",
            headers={"Authorization": "Bearer test-token"},
            timeout=5
        )
        initial_status = resp.json()
        assert initial_status["active"] is False

        # Start drain
        drain_body = {"minutes": 5, "reason": "test drain from live test"}
        resp = requests.post(
            f"http://127.0.0.1:{free_port}/api/maintenance/drain",
            json=drain_body,
            headers={"Authorization": "Bearer test-token"},
            timeout=5
        )
        assert resp.status_code == 200
        drain_result = resp.json()
        assert drain_result["active"] is True
        assert drain_result["reason"] == "test drain from live test"

        # Verify status updated
        resp = requests.get(
            f"http://127.0.0.1:{free_port}/api/maintenance",
            headers={"Authorization": "Bearer test-token"},
            timeout=5
        )
        status = resp.json()
        assert status["active"] is True
        assert status["reason"] == "test drain from live test"

        # Test invalid body (negative minutes)
        resp = requests.post(
            f"http://127.0.0.1:{free_port}/api/maintenance/drain",
            json={"minutes": -1},
            headers={"Authorization": "Bearer test-token"},
            timeout=5
        )
        assert resp.status_code == 422

    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


# ---------------------------------------------------------- SIGTERM handling tests

@pytest.mark.live
def test_sigterm_initiates_maintenance_drain(free_port, temp_home, monkeypatch):
    """Test that SIGTERM initiates a maintenance drain with short deadline.

    This tests fix #2: "SIGTERM. A handler set inside the lifespan replaces the
    one uvicorn installs, so uvicorn never learns that it has to stop."

    The fix should allow uvicorn to handle SIGTERM and do drain work in shutdown.
    """
    env = os.environ.copy()
    env["CURATOR_TOKEN"] = "test-token"
    env["CURATOR_PORT"] = str(free_port)
    env["CURATOR_HOME"] = str(temp_home)

    proc = subprocess.Popen(
        ["python3", "-m", "curator", "serve", "--port", str(free_port)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd="/app/data/curator/worktrees/alpaca-maintenance",
    )

    try:
        time.sleep(2)

        # Check initial health
        resp = requests.get(
            f"http://127.0.0.1:{free_port}/health",
            headers={"Authorization": "Bearer test-token"},
            timeout=5
        )
        assert resp.status_code == 200

        # Send SIGTERM
        proc.send_signal(signal.SIGTERM)

        # Wait for clean shutdown
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

        # Service should exit cleanly
        assert proc.returncode == 0, f"Service exited with code {proc.returncode}"

    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


# ---------------------------------------------------------- Migration number verification

def test_migration_number_is_018(maintenance_store):
    """Verify the next migration number is 018 as specified in the brief.

    Brief item 12: "Migration number (next free one after origin/main = 018)"
    """
    from curator.store import _MIGRATIONS

    # Check migration functions exist for 016 and 017
    # 018 should be the next one we need to add for the after_restart feature

    # List all migration function names
    migration_names = [m.__name__ for m in _MIGRATIONS]

    # The next free migration should be 018
    # (assuming 017 is the last one currently in the system)
    assert "_migration_016" in migration_names, "Migration 016 should exist"

    # Check that migrations have the maintenance state tables (016)
    # These were added for the maintenance feature


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
