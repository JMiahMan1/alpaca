"""Persisted findings index for step-split fixup briefs.

A fixup brief lists its findings as numbered points, and the supervisor hands
them to the worker a step at a time. The number of findings already handed
over lives on the job row (``findings_json``), so a re-review that returns a
fresh verdict, or a restart mid-fixup, continues from the persisted index
instead of renumbering from 1: no finding is silently re-handed or skipped.
"""

from __future__ import annotations

import json
from typing import Any

from ._brief_utils import count_numbered_points
from .store import utc_now_iso


def findings_total_for_brief(job: dict[str, Any]) -> int:
    """Number of numbered points in the job's brief file (0 when there are none).

    The job row's brief_path points at the current brief, so for a fixup job
    this is the number of numbered findings the fixup brief carries.
    """
    brief_path = job.get("brief_path") or ""
    if not brief_path:
        return 0
    return count_numbered_points(brief_path)


def findings_state_from_job(job: dict[str, Any]) -> dict[str, int] | None:
    """Read the persisted findings index ({"total": N, "handled": M}) from a job.

    Accepts the raw JSON string from the store row or an already-parsed dict.
    Returns None when the job carries no index. A stored index that does not
    parse or is inconsistent fails loudly instead of being silently ignored.
    """
    raw = (job or {}).get("findings_json")
    if raw is None or raw == "":
        return None
    if isinstance(raw, dict):
        state = raw
    else:
        try:
            state = json.loads(raw)
        except (TypeError, ValueError) as exc:
            raise RuntimeError(f"invalid findings_json={raw!r}") from exc
    if not isinstance(state, dict):
        raise RuntimeError(f"invalid findings index {state!r}")
    total = state.get("total")
    handled = state.get("handled")
    if (
        not isinstance(total, int)
        or not isinstance(handled, int)
        or isinstance(total, bool)
        or isinstance(handled, bool)
        or total < 0
        or handled < 0
        or handled > total
    ):
        raise RuntimeError(f"invalid findings index {state!r}")
    return {"total": int(total), "handled": int(handled)}


def record_findings_index(store: Any, job_id: str, total: int, handled: int) -> dict[str, int]:
    """Persist the findings index on the job row and return what was stored.

    ``handled`` is clamped into 0..total so a crash mid-write can never leave
    an index that claims more handled than the brief has findings.
    """
    total = max(0, int(total))
    handled = min(max(0, int(handled)), total)
    state = {"total": total, "handled": handled}
    store.execute(
        "UPDATE jobs SET findings_json=?, updated_at=? WHERE id=?",
        (json.dumps(state), utc_now_iso(), job_id),
    )
    return state
