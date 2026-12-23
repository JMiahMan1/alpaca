"""The compact shape of a choice: what a reader needs to explain it.

A choice used to repeat every route in full at every selection (about 500 KB
a row), and the ``SELECTION`` and ``CAPABLE_MODEL_RECHECK`` events held the
same lists again. The compact shape keeps what explains the choice: the
chosen route and the plan's order (route id, native id, score, main reasons),
and for excluded routes the count per reason with up to five examples each.
Target: under 10 KB per choice, in the row and in the event.

Old rows keep the full shape until the background shrink pass rewrites them
(:mod:`curator.shrink`); every reader accepts both shapes. The version marker
tells the two apart: a full-shape ranked value is a JSON list, a compact one
is an object with ``"v": 2``. A full-shape event payload is an object without
``"v"``.

The plan's order is stored for its first :data:`PLAN_CAP` routes and the
total count is always stored, so a reader can see the order was cut. When a
choice would still exceed its byte budget (pathological route ids or
reasons), the stored plan prefix shrinks until it fits; the total count and
the exclusion summary are never cut.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

COMPACT_VERSION = 2

# The plan's order is stored for its first PLAN_CAP routes; the total count
# is always stored, so a reader can see the order was cut.
PLAN_CAP = 40
# Fallback plan prefixes when the budget fit has to shrink the stored order.
PLAN_FIT_STEPS = (40, 20, 10, 5, 1)
# A plan entry keeps at most MAX_REASONS main reasons, each truncated.
MAX_REASONS = 2
REASON_MAX = 70
DETAIL_MAX = 100
# Excluded routes: count per reason, up to EXCLUDED_EXAMPLES examples each.
EXCLUDED_EXAMPLES = 5
# Policy reasons are short fixed strings; the cap only guards a pathological
# old row from blowing the exclusion summary past its share of the budget.
REASON_KEY_MAX = 120
# The per-choice targets from the brief: under 10 KB in the row and in the
# event. The fit steps below hold a choice inside these bounds.
ROW_BUDGET_BYTES = 10 * 1024
EVENT_BUDGET_BYTES = 10 * 1024


def _clean(text: Any, limit: int) -> str:
    return str(text or "")[:limit]


def _dumps(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _byte_len(text: str) -> int:
    return len(text.encode("utf-8"))


# --------------------------------------------------------------------- plan


def plan_entry(candidate: dict[str, Any]) -> list[Any]:
    """One stored plan route: ``[route_id, native_id, score, main reasons]``."""
    reasons = [_clean(item, REASON_MAX) for item in (candidate.get("reasons") or [])]
    return [candidate.get("route_id"), candidate.get("native_id"), candidate.get("score"), reasons[:MAX_REASONS]]


def compact_plan(ranked: Sequence[dict[str, Any]], cap: int = PLAN_CAP) -> dict[str, Any]:
    """The stored plan's order: the first ``cap`` routes plus the total count."""
    return {
        "v": COMPACT_VERSION,
        "total": len(ranked),
        "plan": [plan_entry(item) for item in ranked[:cap]],
    }


# ---------------------------------------------------------------- exclusions


def excluded_example(item: dict[str, Any]) -> dict[str, Any]:
    """One stored exclusion example; the reason lives in the group key."""
    return {
        "route_id": item.get("route_id"),
        "native_id": item.get("native_id"),
        "provider": item.get("provider"),
        "detail": _clean(item.get("detail"), DETAIL_MAX),
    }


def compact_exclusions(excluded: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Count per exclusion reason with up to five examples each."""
    by_reason: dict[str, dict[str, Any]] = {}
    for item in excluded:
        if not isinstance(item, dict):
            continue
        reason = str(item.get("reason") or "unknown")[:REASON_KEY_MAX]
        bucket = by_reason.setdefault(reason, {"count": 0, "examples": []})
        bucket["count"] += 1
        if len(bucket["examples"]) < EXCLUDED_EXAMPLES:
            bucket["examples"].append(excluded_example(item))
    return {"v": COMPACT_VERSION, "total": len(excluded), "by_reason": by_reason}


# ------------------------------------------------------------------- the row


def compact_selection_row(
    ranked: Sequence[dict[str, Any]], excluded: Sequence[dict[str, Any]]
) -> tuple[str, str]:
    """The ``(ranked_json, excluded_json)`` pair for one selection row.

    Both columns are stored compact and together stay under
    :data:`ROW_BUDGET_BYTES`: when the pair is too big the stored plan
    prefix shrinks (the totals and the exclusion summary never do).
    """
    excluded_json = _dumps(compact_exclusions(excluded))
    cap = PLAN_CAP
    ranked_json = _dumps(compact_plan(ranked, cap))
    while _byte_len(ranked_json) + _byte_len(excluded_json) > ROW_BUDGET_BYTES:
        steps = [step for step in PLAN_FIT_STEPS if step < cap]
        if not steps:
            break
        cap = steps[0]
        ranked_json = _dumps(compact_plan(ranked, cap))
    return ranked_json, excluded_json


def shrink_ranked_json(ranked_json: str | None) -> str | None:
    """The compact ranked_json for an old full-shape value.

    ``None`` means there is nothing to rewrite: the value is already compact,
    empty, or unparseable (the pass marks such rows without changing them).
    """
    parsed = _loads(ranked_json)
    if isinstance(parsed, dict) and parsed.get("v") == COMPACT_VERSION:
        return None
    if not isinstance(parsed, list):
        return None
    return _dumps(compact_plan([item for item in parsed if isinstance(item, dict)]))


def shrink_excluded_json(excluded_json: str | None) -> str | None:
    """The compact excluded_json for an old full-shape value; None: nothing to do."""
    parsed = _loads(excluded_json)
    if isinstance(parsed, dict) and parsed.get("v") == COMPACT_VERSION:
        return None
    if not isinstance(parsed, list):
        return None
    return _dumps(compact_exclusions([item for item in parsed if isinstance(item, dict)]))


def is_compact_selection_row(ranked_json: str | None, excluded_json: str | None) -> bool:
    """True when both columns already carry the compact shape."""
    ranked = _loads(ranked_json)
    if isinstance(ranked, dict) and ranked.get("v") == COMPACT_VERSION:
        excluded = _loads(excluded_json)
        return not (isinstance(excluded, list) and excluded)
    return False


# ------------------------------------------------------------------- events


def _selection_reason(chosen: list[Any] | None, plan_total: int, excluded_total: int) -> str:
    """The one-line explanation the job page's generic event reader shows."""
    if chosen is None:
        return f"no eligible route; {excluded_total} excluded"
    native = chosen[1] if len(chosen) > 1 else ""
    if plan_total > 0:
        return f"chosen {native}; {plan_total} ranked, {excluded_total} excluded"
    return f"chosen {native}; {excluded_total} excluded"


def build_selection_event(
    selection_id: str,
    plan_entries: Sequence[Sequence[Any]],
    plan_total: int,
    excluded: Sequence[dict[str, Any]],
    paid_disposition: str,
    reasons: Sequence[str],
) -> dict[str, Any]:
    """One compact ``SELECTION`` event payload from stored plan entries.

    Keeps what the job page shows and what the old payload carried: the
    selection id, the plan's order (capped), the exclusion summary, the paid
    disposition, and the selection reasons. A one-line ``reason`` explains
    the choice for readers that show only a summary field.
    """
    entries = [list(entry) for entry in plan_entries]
    excluded_json = compact_exclusions(excluded)
    chosen = entries[0] if entries else None
    payload = {
        "v": COMPACT_VERSION,
        "selection_id": selection_id,
        "reason": _selection_reason(chosen, plan_total, excluded_json["total"]),
        "chosen": chosen,
        "plan": entries,
        "plan_total": plan_total,
        "excluded": excluded_json,
        "paid_disposition": paid_disposition,
        "reasons": list(reasons or []),
    }
    # Budget fit: shrink the stored plan prefix, never the totals or the
    # exclusion summary, until the event is under the per-choice target.
    if _byte_len(_dumps(payload)) > EVENT_BUDGET_BYTES:
        trimmed = entries
        for cap in PLAN_FIT_STEPS:
            trimmed = list(entries[:cap])
            payload["plan"] = trimmed
            if _byte_len(_dumps(payload)) <= EVENT_BUDGET_BYTES:
                break
        payload["reason"] = _selection_reason(
            trimmed[0] if trimmed else None, plan_total, excluded_json["total"]
        )
    return payload


def selection_event_payload(
    selection_id: str,
    ranked: Sequence[dict[str, Any]],
    excluded: Sequence[dict[str, Any]],
    paid_disposition: str,
    reasons: Sequence[str],
) -> dict[str, Any]:
    """The compact ``SELECTION`` event payload for a fresh selection."""
    plan = compact_plan(ranked)
    return build_selection_event(
        selection_id, plan["plan"], plan["total"], excluded, paid_disposition, reasons
    )


def recheck_event_payload(
    job_id: str,
    reason: str,
    catalog_refreshed: bool,
    refresh_throttled: bool,
    ranked: Sequence[dict[str, Any]],
    excluded: Sequence[dict[str, Any]],
    group_with_capacity: str,
) -> dict[str, Any]:
    """The compact ``CAPABLE_MODEL_RECHECK`` event payload.

    Keeps every field the old payload carried (the job page and the
    notifier read ``reason``, ``found``, and ``group_with_capacity``); the
    capable list is capped like the plan and the excluded lists become the
    count-per-reason summary.
    """
    natives = [str(item.get("native_id") or "") for item in ranked]
    excluded_json = compact_exclusions(excluded)
    payload = {
        "v": COMPACT_VERSION,
        "job_id": job_id,
        "reason": reason,
        "catalog_refreshed": catalog_refreshed,
        "refresh_throttled": refresh_throttled,
        "capable_routes": natives[:PLAN_CAP],
        "capable_total": len(natives),
        "found": bool(natives),
        "group_with_capacity": group_with_capacity,
        "excluded": excluded_json,
    }
    if _byte_len(_dumps(payload)) > EVENT_BUDGET_BYTES:
        while payload["capable_routes"] and _byte_len(_dumps(payload)) > EVENT_BUDGET_BYTES:
            payload["capable_routes"] = payload["capable_routes"][:-1]
    return payload


# ------------------------------------------------------- shrinking old events


def _loads(value: Any) -> Any:
    if not value:
        return None
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return None


def shrink_selection_event_payload(payload: dict[str, Any], selection_row: dict[str, Any] | None) -> dict[str, Any]:
    """Rewrite one old ``SELECTION`` payload into the compact shape.

    The old payload's ``ranked`` list holds native ids only, so the plan's
    scores and reasons come from the selection row (already compact, or old
    full shape). When the row is gone, the order the event itself recorded is
    kept with what the event has.
    """
    ranked = payload.get("ranked") or []
    excluded = [item for item in (payload.get("excluded") or []) if isinstance(item, dict)]
    plan_entries: list[list[Any]] | None = None
    plan_total = len(ranked)
    if selection_row is not None:
        parsed = _loads(selection_row.get("ranked_json"))
        if isinstance(parsed, dict) and parsed.get("v") == COMPACT_VERSION:
            plan_entries = [list(entry) for entry in (parsed.get("plan") or [])]
            plan_total = int(parsed.get("total") or plan_total)
        elif isinstance(parsed, list):
            candidates = [item for item in parsed if isinstance(item, dict)]
            plan_entries = [plan_entry(item) for item in candidates[:PLAN_CAP]]
            plan_total = len(candidates)
    if plan_entries is None:
        plan_entries = [[None, native, None, []] for native in ranked[:PLAN_CAP]]
    return build_selection_event(
        str(payload.get("selection_id") or ""),
        plan_entries,
        plan_total,
        excluded,
        str(payload.get("paid_disposition") or ""),
        [str(item) for item in (payload.get("reasons") or [])],
    )


def shrink_recheck_event_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Rewrite one old ``CAPABLE_MODEL_RECHECK`` payload into the compact shape."""
    natives = [str(item) for item in (payload.get("capable_routes") or [])]
    excluded = [item for item in (payload.get("excluded") or []) if isinstance(item, dict)]
    return recheck_event_payload(
        str(payload.get("job_id") or ""),
        str(payload.get("reason") or ""),
        bool(payload.get("catalog_refreshed")),
        bool(payload.get("refresh_throttled")),
        [{"native_id": native} for native in natives],
        excluded,
        str(payload.get("group_with_capacity") or ""),
    )


def shrink_event_payload(
    event_type: str, payload_json: str | None, selection_row: dict[str, Any] | None
) -> str | None:
    """The compact payload_json for one old event; None: nothing to rewrite.

    ``None`` covers payloads that are already compact, empty, or of another
    type: the pass marks such rows without changing them.
    """
    payload = _loads(payload_json)
    if not isinstance(payload, dict) or payload.get("v") == COMPACT_VERSION:
        return None
    if event_type == "SELECTION":
        return _dumps(shrink_selection_event_payload(payload, selection_row))
    if event_type == "CAPABLE_MODEL_RECHECK":
        return _dumps(shrink_recheck_event_payload(payload))
    return None
