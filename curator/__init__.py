"""Alpaca model curator: route discovery, health probes, policy, and job supervision.

Phase 1 replaces the hand-written runner and watcher scripts (``oc_free_run.sh``,
``queue_run.sh``, ``lane.sh``, ``provider_status.py``, ``stallwatch.sh``,
``ocmon.sh``, ``watch_mission.sh``, plus the ad-hoc session cleanup) with an
importable package plus a CLI::

    python -m curator run --brief <path> --worktree <path>
    python -m curator watch <job-id>

The design lives in ``docs/MODEL_CURATOR.md``. This package is deliberately
dependency-free: standard-library SQLite, subprocess, and JSON only, so it runs
on the host next to existing worktrees and native harness CLIs.
"""

from __future__ import annotations

__version__ = "0.1.0"

# Schema version of the persisted store. Bumped by ``curator/store.py``
# migrations; never edited in place while a job may be running (section 9.1).
SCHEMA_VERSION = 4

# Public API surface used by the CLI and later phases.
__all__ = ["SCHEMA_VERSION", "__version__", "roster"]
