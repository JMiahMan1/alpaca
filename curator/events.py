"""Structured event projection: one JSON line per persisted event.

Every line begins with ``{"event"`` so a reader, human or script, can
prefix-match the event type without parsing the JSON first. Sorting the rest
of the keys keeps two lines of the same type byte-identical. The compatibility
lines (``COMMIT``, ``IDLE15m``, ``STALL_CHECK``, ``STALLED``, ``RESTARTED``,
``DONE``, ``FAILED``, ``HEARTBEAT``) are human projections of the same
persisted events and live with the supervisor.
"""

from __future__ import annotations

import json
from typing import Any


def event_payload(
    event_type: str,
    payload: dict[str, Any] | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """The ordered fields of one structured event: the type comes first."""
    fields: dict[str, Any] = {"event": event_type}
    source = payload or {}
    for key in sorted(source):
        fields[key] = source[key]
    fields.update(extra)
    return fields


def event_line(
    event_type: str,
    payload: dict[str, Any] | None = None,
    **extra: Any,
) -> str:
    """Serialize one structured event line, ``{"event": ...}`` first."""
    return json.dumps(event_payload(event_type, payload, **extra))
