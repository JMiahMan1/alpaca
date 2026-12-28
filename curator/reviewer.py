"""Independent AI reviewer and bounded auto-fixup for curator jobs.

A finished job lands in ``awaiting_review``. The reviewer picks a *different*
high-rated healthy route than the worker (an independent second opinion), reads
the brief plus the committed diff, asks for a strict JSON verdict, and - when
issues are found and auto-fixup is enabled - writes a crisp fixup brief and
queues a fixup run back onto the priority queue. Up to ``MAX_AI_FIXUP_ROUNDS``
fixup rounds are attempted before the job is left in ``awaiting_review``
for human inspection.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shlex
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .checks import detect_test_failure_in_report
from .look import household_chat_models
from .own_changes import comparison_point, own_commits
from .policy import Constraints, bootstrap_scores, select
from .probes import RouteProbeState
from .scoring import STRENGTH_ORDER, family_of_route
from .store import epoch_to_iso, get_cooling_routes

log = logging.getLogger("curator.reviewer")

#: At most this many AI fixup rounds are queued for one job before escalating
#: to human review. Keeps the automatic fixup loop bounded.
MAX_AI_FIXUP_ROUNDS = 6

#: The review brief and diff are truncated to these sizes so one job cannot
#: starve the context window of the reviewer route.
BRIEF_MAX_CHARS = 16000
DIFF_MAX_CHARS = 80000

#: Max independent reviewer candidates tried before giving up.
MAX_REVIEWER_ATTEMPTS = 5
#: Default timeout (seconds) for one AI reviewer run. A large change takes a good
#: model longer than the 7 minutes this used to be: it reads files on its own.
DEFAULT_REVIEWER_TIMEOUT_S = 900.0
#: A reviewer gets this many times what it usually needs (three of four of its
#: finished reviews), within these bounds. Half of all reviews end in under a
#: minute, yet a stuck one was waited for 15 minutes each time (Dec 2026).
REVIEWER_PACE_FACTOR = 3.0
REVIEWER_MIN_TIMEOUT_S = 300.0
REVIEWER_PACE_MIN_COUNT = 5
#: A reviewer that failed this often in a day, and more often than it answered, is asked last.
REVIEWER_FAILS_MIN = 4
#: Asked this often without one usable review, a model is not asked any more.
REVIEWER_USELESS_MIN = 3
#: Time for a reviewer to restate its prose review as JSON, and how much it gets.
RESTATE_TIMEOUT_S = 120.0
RESTATE_MAX_CHARS = 20_000
#: Time for a reviewer that stopped without a verdict to give it, in its own session.
FINISH_TIMEOUT_S = 240.0

#: Probe states that mean a route is not a viable independent reviewer right now.
_UNHEALTHY_PROBE_STATES = frozenset(
    {"unavailable", "rate_limited", "quota_exhausted", "paid_only", "safety_blocked", "timeout"}
)

#: Event payload keys used by the fixup loop.
FIXUP_ROUND_KEY = "fixup_round"


def reviewer_timeout(store: Any, native_id: str) -> float:
    """How long this reviewer may take, from its own finished reviews of the last two weeks."""
    rows = store.fetchall(
        "SELECT json_extract(payload_json, '$.seconds') AS s FROM job_events"
        " WHERE type IN ('AI_REVIEW_APPROVED', 'AI_REVIEW_FINDINGS')"
        " AND json_extract(payload_json, '$.reviewer_model')=? AND created_at>=? AND s IS NOT NULL",
        (native_id, epoch_to_iso(time.time() - 14 * 86400)),
    )
    seconds = sorted(float(row["s"]) for row in rows)
    if len(seconds) < REVIEWER_PACE_MIN_COUNT:
        return DEFAULT_REVIEWER_TIMEOUT_S
    usual = seconds[min(len(seconds) - 1, len(seconds) * 3 // 4)]
    return min(DEFAULT_REVIEWER_TIMEOUT_S, max(REVIEWER_MIN_TIMEOUT_S, usual * REVIEWER_PACE_FACTOR))


def failing_reviewers(store: Any) -> set[str]:
    """Reviewers that gave no usable answer more often than one, over the last day.

    They stay usable, behind the others. A launch fault (``OSError``) is ours, not the model's, and a
    full provider says nothing about the model either: its route rests as long as it said.
    Repeated silent hangs (``no word from it``) DO count so chronically stalling routes drop behind
    responsive ones instead of burning 3 minutes at the front of every review.
    """
    rows = store.fetchall(
        "SELECT json_extract(payload_json, '$.reviewer_model') AS model,"
        " SUM(type='AI_REVIEW_FALLBACK') AS failed, SUM(type<>'AI_REVIEW_FALLBACK') AS answered FROM job_events"
        " WHERE type IN ('AI_REVIEW_FALLBACK', 'AI_REVIEW_APPROVED', 'AI_REVIEW_FINDINGS', 'AI_REVIEW_WEAK')"
        " AND created_at>=?"
        " AND (COALESCE(json_extract(payload_json, '$.reason'), '')"
        "      NOT IN ('OSError', 'rate_limited', 'capacity_limited', 'quota_exhausted')"
        "      OR LOWER(COALESCE(json_extract(payload_json, '$.detail'), '')) LIKE '%no word from it%')"
        " GROUP BY model",
        (epoch_to_iso(time.time() - 86400),),
    )
    return {str(r["model"]) for r in rows if r["failed"] >= REVIEWER_FAILS_MIN and r["failed"] > r["answered"]}


def useless_reviewers(store: Any) -> set[str]:
    """Models that were asked for reviews in the last two weeks and never gave one.

    Each of them costs a waiting job up to a quarter of an hour, so they are not asked at all. After two
    weeks they get another chance.
    """
    rows = store.fetchall(
        "SELECT json_extract(payload_json, '$.reviewer_model') AS model FROM job_events"
        " WHERE type IN ('AI_REVIEW_FALLBACK', 'AI_REVIEW_APPROVED', 'AI_REVIEW_FINDINGS', 'AI_REVIEW_WEAK')"
        " AND created_at>=? AND COALESCE(json_extract(payload_json, '$.reason'), '')"
        " NOT IN ('OSError', 'FileNotFoundError', 'LocalProbeBusy', 'rate_limited', 'capacity_limited', 'quota_exhausted')"
        " GROUP BY model HAVING SUM(type='AI_REVIEW_FALLBACK') >= ? AND SUM(type<>'AI_REVIEW_FALLBACK') = 0",
        (epoch_to_iso(time.time() - 14 * 86400), REVIEWER_USELESS_MIN),
    )
    return {str(row["model"]) for row in rows}


def _native_id(route: Any) -> str:
    if isinstance(route, str):
        return route
    return str(route.get("native_id") or route.get("id") or "")


def _rate(route: Any) -> float:
    try:
        return float(route.get("rating") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _healthy(route: Any) -> bool:
    state = str(route.get("health") or route.get("state") or "ok").lower()
    return state not in {"unavailable", "rate_limited", "quota_exhausted", "paid_only", "safety_blocked"}


def _filter_independent_candidates(
    routes: list[dict[str, Any]],
    authors: set[str],
    privacy: str,
    is_healthy_probe: callable,
    store: Any,
    *,
    exclude_authors: bool = True,
    cooling_route_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Filter routes for independent reviewer candidates.

    Applies privacy, free, healthy, not cooling, native-required, and (when
    ``exclude_authors``) the author exclusion. The normal rank path keeps the
    author filter at the end so its "below-author" semantics are unchanged;
    the choice when nobody like that is open wants the author excluded up front.

    Cooling is checked in one pass: the caller may pass ``cooling_route_ids``
    (a set of route ids already cooling) to avoid one query per route.
    """
    cooling = set(get_cooling_routes(store)) if cooling_route_ids is None else cooling_route_ids
    candidates: list[dict[str, Any]] = []
    for route in routes:
        native = _native_id(route)
        if not native:
            continue
        if exclude_authors and native in authors:
            continue
        if not bool(route.get("free")):
            continue
        if privacy == "private" and str(route.get("privacy_class") or "") != "local":
            continue
        if not is_healthy_probe(route):
            continue
        if str(route.get("id") or "") in cooling:
            continue
        candidates.append(route)
    return candidates


def _dedupe_by_native_id(routes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """De-duplicate routes by native_id, preserving order."""
    seen: set[str] = set()
    deduped: list[dict[str, Any]] = []
    for route in routes:
        native = _native_id(route)
        if native and native not in seen:
            seen.add(native)
            deduped.append(route)
    return deduped


def _effective_rating(entry: tuple[float | None, float, int]) -> float:
    """Effective review score: family prior when rating is unknown (None).

    Measured 0.0 stays measured; only a missing rating falls back to the family prior.
    """
    rating, family_prior, _samples = entry
    return family_prior if rating is None else rating


def _build_rating_lookup(roster: Any) -> tuple[dict[str, tuple[float | None, float, int]], dict[str, tuple[float | None, float, int]]]:
    """Build route_id- and native_id-keyed review rating lookups in one pass.

    Returns ``(by_route, by_native)`` where each value is
    ``(rating, family_prior, samples)``:

    - ``rating`` is the card's review score, or ``None`` when the card carries no
      review rating at all (unknown),
    - ``family_prior`` is the prior used only when the rating is unknown,
    - ``samples`` is the number of held-up/rejected review rows behind the score.

    The route_id-keyed dict lets the same model name from different providers
    each get its own entry. The native_id-keyed dict keeps the best effective
    rating across a model's cards (the author block only needs one entry).
    """
    by_route: dict[str, tuple[float | None, float, int]] = {}
    by_native: dict[str, tuple[float | None, float, int]] = {}
    if roster is None:
        return by_route, by_native
    for card in roster.get_all_cards().values():
        rating = card.get_rating("review")
        detail = card.get_rating_detail("review")
        family_prior = 0.0
        samples = 0
        if detail:
            if detail.get("family_prior") is not None:
                family_prior = float(detail["family_prior"])
            try:
                samples = int(detail.get("samples", 0))
            except (TypeError, ValueError):
                samples = 0
        entry = (rating, family_prior, samples)
        rid = str(card.route_id or "")
        if rid:
            by_route[rid] = entry
        native = str(card.native_id or "")
        if native:
            prev = by_native.get(native)
            if prev is None or _effective_rating(entry) > _effective_rating(prev):
                by_native[native] = entry
    return by_route, by_native


def _get_review_rating(lookup: dict[str, tuple[float | None, float, int]], route_id: str) -> float:
    """Get the effective review rating for a route_id.

    Family prior is preferred only when the card carries no measured rating,
    so a measured 0.0 stays a measured 0.0. Unknown route_ids (absent from the
    roster) return 0.0.
    """
    entry = lookup.get(route_id)
    if entry is None:
        return 0.0
    return _effective_rating(entry)


def _is_unproven(lookup: dict[str, tuple[float | None, float, int]], route: dict[str, Any]) -> bool:
    """Whether a route carries no measured review evidence (samples <= 0)."""
    entry = lookup.get(str(route.get("id") or ""))
    if entry is None:
        return True
    rating, _prior, samples = entry
    return rating is None or samples <= 0


def _author_model(curator: Any, job: dict[str, Any]) -> str:
    """The model that actually authored the job's code.

    Prefers the persisted job row (latest attempt's route native_id) so the
    reviewer is a genuinely independent second opinion, never the worker model.
    Falls back to the caller's model hint when the job row is unavailable.
    """
    model = str(job.get("model") or job.get("requested_model") or "")
    job_id = job.get("id") or ""
    get_job = getattr(curator, "job", None)
    if callable(get_job) and job_id:
        try:
            row = get_job(job_id)
        except Exception:
            row = None
        if row is not None:
            persisted = str(row.get("model") or row.get("requested_model") or "")
            if persisted:
                return persisted
    return model


def author_models(curator: Any, job: dict[str, Any]) -> set[str]:
    """Every model that worked on this job since another one last reviewed it, read from its events.

    The jobs table has no model column and several models may take turns on one
    job, so the single name of :func:`_author_model` missed them (Dec 2026: a
    model approved its own work). What an earlier review has seen is no longer unread work: with every
    model of every round counted, a long job had no good reviewer left and waited for weak ones.
    """
    models: set[str] = set()
    store = getattr(curator, "store", None)
    if store is not None and job.get("id"):
        rows = store.fetchall(
            "SELECT DISTINCT json_extract(payload_json, '$.native_id') AS native_id FROM job_events"
            " WHERE job_id=? AND type IN ('HEARTBEAT', 'DONE') AND sequence > COALESCE((SELECT MAX(sequence)"
            " FROM job_events WHERE job_id=? AND type='AI_REVIEW_FINDINGS'), 0)",
            (job["id"], job["id"]),
        )
        models = {str(row["native_id"]) for row in rows if row["native_id"]}
    # The job's main model is the one with the most tries, also when none of them led to anything.
    return models or {_author_model(curator, job)} - {""}


def _finishing_author_models(curator: Any, job: dict[str, Any]) -> set[str]:
    """Models that actually reached DONE since the last review.

    Used only as a deadlock-breaker when every non-author reviewer has already
    been tried or is cooling: a model that only emitted a HEARTBEAT before
    falling through can still provide an independent review, while the model
    that actually finished the work never reviews itself.
    """
    store = getattr(curator, "store", None)
    if store is not None and job.get("id"):
        rows = store.fetchall(
            "SELECT DISTINCT json_extract(payload_json, '$.native_id') AS native_id FROM job_events"
            " WHERE job_id=? AND type='DONE' AND sequence > COALESCE((SELECT MAX(sequence)"
            " FROM job_events WHERE job_id=? AND type='AI_REVIEW_FINDINGS'), 0)",
            (job["id"], job["id"]),
        )
        done_models = {str(row["native_id"]) for row in rows if row["native_id"]}
        if done_models:
            return done_models
    return {_author_model(curator, job)} - {""}


def rank_reviewer_routes(
    curator: Any,
    job: dict[str, Any],
    *,
    limit: int = MAX_REVIEWER_ATTEMPTS,
    exclude_route_ids: set[str] | frozenset[str] | None = None,
) -> list[dict[str, Any]]:
    """Rank independent reviewer candidates for one job by review rating.

    Returns up to ``limit`` route dicts: first the models whose approval can finish
    the job (strong, with measured reviews), the best rated first; then the others
    rated at least like the author; with none of them open now, at once the household's
    own model and then the best of the rest. The author never reviews its own job. A
    private job only ever sees local routes.

    Candidates come from ``policy.select`` with ``kind='reasoning_planning'``,
    ``free_only=True`` and real ``bootstrap_scores``. Routes whose probe state
    is unavailable/rate_limited/quota_exhausted/paid_only/safety_blocked/timeout
    are filtered out, and routes with a verified ok probe state
    (``tool_state == 'ok'`` or ``text_state == 'ok'``) are boosted ahead of
    unknown-probe routes while preserving policy ranking within each group.
    Then sorted by review rating (descending).
    """
    authors = author_models(curator, job)
    privacy = str(job.get("privacy") or "private")

    # Get roster once at the start for efficient lookups
    roster = getattr(curator, "roster", None)

    constraints = Constraints(
        kind="reasoning_planning",
        free_only=True,
        privacy=privacy,
    )
    routes = list(curator.catalog.routes())
    # Of the local models only the household's own, before anything is chosen: loading another one takes
    # the voice assistant away. Filtered later, the choice after a long wait still took the others.
    household = household_chat_models()
    if household is not None:
        routes = [
            r for r in routes
            if str(r.get("privacy_class") or "") != "local" or _native_id(r).split("/", 1)[-1] in household
        ]

    # The household's own model is the last resort: it is still tried.
    if privacy != "private":
        useless = useless_reviewers(curator.store)
        routes = [r for r in routes if _native_id(r) not in useless or str(r.get("privacy_class") or "") == "local"]

    # One probe-state pass for everything: the policy call, the health helpers,
    # and the verified/unknown boost all read this single dict. A route without
    # a state in it falls back to a default probe state, as before.
    probe_states = curator._probe_states(routes) if hasattr(curator, "_probe_states") else {}

    # One cooling query for the whole set, not one per route.
    cooling_route_ids = set(get_cooling_routes(curator.store))
    excluded_ids = {str(rid) for rid in (exclude_route_ids or ()) if rid}
    if excluded_ids:
        cooling_route_ids |= excluded_ids

    try:
        selection = select(
            curator.store,
            constraints,
            routes,
            probe_states,
            bootstrap_scores(curator.store, routes),
        )
    except Exception:
        selection = None

    ranked: list[dict[str, Any]] = []
    if selection is not None:
        ranked = [candidate.route for candidate in selection.ranked]

    def probe_state(route_id: str) -> RouteProbeState:
        state = probe_states.get(str(route_id))
        return state if state is not None else RouteProbeState(route_id=route_id)

    def probe_state_name(route: dict[str, Any]) -> str:
        state = probe_state(str(route.get("id") or ""))
        return str(state.tool_state or state.text_state or "unknown")

    def is_healthy_probe(route: dict[str, Any]) -> bool:
        return probe_state_name(route) not in _UNHEALTHY_PROBE_STATES

    def is_verified_ok(route: dict[str, Any]) -> bool:
        state = probe_state(str(route.get("id") or ""))
        return str(state.tool_state) == "ok" or str(state.text_state) == "ok"

    candidates: list[dict[str, Any]] = _filter_independent_candidates(
        ranked, authors, privacy, is_healthy_probe, curator.store,
        exclude_authors=False,
        cooling_route_ids=cooling_route_ids,
    )

    # Last-resort scan so a test-only catalog still gets reviewers when the
    # full policy chain returned nothing. When the job is private, never return
    # a hosted route. Respect cooling/excluded and disabled routes so cooling
    # providers are not hammered every recovery tick.
    if not candidates:
        for route in routes:
            if route.get("enabled") is False:
                continue
            if str(route.get("id") or "") in cooling_route_ids:
                continue
            if privacy == "private" and str(route.get("privacy_class") or "") != "local":
                continue
            if not bool(route.get("free")):
                continue
            if not is_healthy_probe(route):
                continue
            candidates.append(route)

    # The household's own models review only when no free online one is open, or
    # when the job is private (Dec 2026: two failed answers were enough to start
    # a large local model that kept seven processor cores busy for half an hour).
    hosted = [r for r in candidates if str(r.get("privacy_class") or "") != "local"]
    authors_only = all(_native_id(r) in authors for r in hosted)
    if hosted and not authors_only:
        candidates = hosted

    # Boost verified-ok probe routes ahead of unknown-probe routes, preserving
    # policy ranking within each group.
    verified = [r for r in candidates if is_verified_ok(r)]
    unknown = [r for r in candidates if not is_verified_ok(r)]
    ordered = verified + unknown

    failing = failing_reviewers(curator.store)

    # Build efficient rating lookup with family_prior (Point 3: one pass, O(1) lookups)
    by_route, by_native = _build_rating_lookup(roster) if roster else ({}, {})

    # Get author's review rating from roster (if available), using family prior if unknown
    # Fall back to family prior only when rating is absent (None), keeping measured 0.0 distinct
    author_review_rating = 0.0
    if roster:
        for author_native_id in authors:
            entry = by_native.get(author_native_id)
            if entry is not None:
                author_rating = _effective_rating(entry)
                if author_rating > author_review_rating:
                    author_review_rating = author_rating

    # Sort by review rating (descending), drop models rated below author.
    # If roster is unavailable, fall back to old strong-first order (strong reviewers first).
    if roster:
        def review_rating(route: dict[str, Any]) -> float:
            return _get_review_rating(by_route, str(route.get("id") or ""))

        # First the reviewers whose approval finishes the job (a weak one's answer
        # needs a second review), the best rated first. One that keeps failing stays
        # usable, behind the others.
        def settles(route: dict[str, Any]) -> bool:
            return is_strong_reviewer(route) and not _is_unproven(by_route, route)

        ordered.sort(key=lambda route: (_native_id(route) in failing, not settles(route), -review_rating(route)))

        # Gather unproven candidates BEFORE the below-author drop: a route is
        # unproven when the roster card carries no measured review samples.
        is_small_fix = bool(job.get("small_fix"))
        unproven: list[dict[str, Any]] = []
        if is_small_fix:
            for route in ordered:
                if not bool(route.get("free")):
                    continue
                if _native_id(route) in authors:
                    continue
                if _is_unproven(by_route, route):
                    unproven.append(route)

        # A model rated below the author comes only after the others, unless it is strong
        # and proven: the best rated reviewer writes most of the code.
        ordered = [r for r in ordered if settles(r) or review_rating(r) >= author_review_rating]

        # Exploration: 1 in 10 reviews goes to most promising unproven free model
        # (small changes only). Use stable hash from job id, not random (Point 4).
        if is_small_fix and unproven:
            job_id = str(job.get("id") or "")
            if job_id:
                hash_val = int(hashlib.md5(job_id.encode()).hexdigest()[:8], 16)
                if (hash_val % 10) == 0:  # 1 in 10
                    # Move the top unproven to front even if it sits below the author
                    top_unproven = unproven[0]
                    if top_unproven in ordered:
                        ordered.remove(top_unproven)
                    ordered.insert(0, top_unproven)
    else:
        # Fallback: old strong-first order. Log once per process.
        if not getattr(rank_reviewer_routes, "_fallback_logged", False):
            log.warning("Roster unavailable; reviewer selection falling back to strong-first order")
            rank_reviewer_routes._fallback_logged = True
        ordered.sort(key=lambda route: (not is_strong_reviewer(route), _native_id(route) in failing))

    # The author never reviews its own work.
    result = [r for r in ordered if _native_id(r) not in authors]
    if not result:
        # Nobody rated like the author can be asked now. A review never waits for one: next comes the
        # household's own model, then the best of the others.
        result = _filter_independent_candidates(
            routes, authors, privacy, is_healthy_probe, curator.store, cooling_route_ids=cooling_route_ids,
        )
        result.sort(key=lambda r: (
            str(r.get("privacy_class") or "") != "local",
            _native_id(r) in failing,
            -_get_review_rating(by_route, str(r.get("id") or "")),
        ))
    if not result and exclude_route_ids:
        # Every independent non-author reviewer was already tried or is cooling.
        # On jobs that fell through many routes before finishing, relax the
        # block from HEARTBEAT+DONE to DONE-only so a responsive model that
        # never finished the job can break the deadlock (never the finishing author).
        finishing_authors = _finishing_author_models(curator, job)
        if finishing_authors < authors:
            result = _filter_independent_candidates(
                routes, finishing_authors, privacy, is_healthy_probe, curator.store,
                cooling_route_ids=cooling_route_ids,
            )
            result.sort(key=lambda r: (
                str(r.get("privacy_class") or "") == "local",
                _native_id(r) in failing,
                -_get_review_rating(by_route, str(r.get("id") or "")),
            ))
    result = _dedupe_by_native_id(result)
    if limit is None:
        return result
    try:
        return result[:max(1, int(limit))]
    except (TypeError, ValueError):
        return result[:MAX_REVIEWER_ATTEMPTS]


#: Capable flagship families whose approvals may settle a job even when not
#: listed in STRENGTH_ORDER above. Small/fast models (nano, lightning, mini)
#: stay excluded so they cannot settle or override reviews on their own.
_EXTRA_STRONG_REVIEW_FAMILIES = (
    "nemotron-3.5-super",
    "gpt-6-luna",
    "laguna-xs",
    "qwen4-35b",
    "qwen3-6-35b",
)

#: Families whose approval may finish a job. A weaker model may still report
#: faults, but its "looks fine" decides nothing (Dec 2026: a very small model
#: approved work that was missing the screen it was asked for).
STRONG_REVIEW_FAMILIES = tuple(dict.fromkeys(
    (*STRENGTH_ORDER["reasoning_planning"], *STRENGTH_ORDER["backend_agentic"][:4], *_EXTRA_STRONG_REVIEW_FAMILIES)
))


def is_strong_reviewer(route: dict[str, Any]) -> bool:
    name = f"{family_of_route(route)} {_native_id(route)}".lower()
    return any(family in name for family in STRONG_REVIEW_FAMILIES)


def _is_unproven_route(curator: Any, route: dict[str, Any]) -> bool:
    """Whether a route carries no measured review evidence (samples <= 0).

    A route missing from the roster is treated as proven: with no roster there
    is no review evidence at all, and the legacy strong-or-private path must
    not be blocked by an absent card. No roster at all is the same. Only a
    measured card with samples == 0 (the family prior with no reviews behind
    it) is unproven.
    """
    roster = getattr(curator, "roster", None)
    if roster is None:
        return False
    get_card = getattr(roster, "get_card_by_route", None)
    card = get_card(str(route.get("id") or "")) if callable(get_card) else None
    if card is None:
        return False
    detail = card.get_rating_detail("review")
    if not detail:
        return False
    try:
        samples = int(detail.get("samples", 0))
    except (TypeError, ValueError):
        samples = 0
    return samples <= 0


def approval_counts(curator: Any, job: dict[str, Any], route: dict[str, Any]) -> bool:
    """Whether this reviewer's approval may finish the job.

    A strong reviewer with measured reviews always counts. A weaker or unproven
    one counts only when waiting is pointless: no other eligible, healthy model
    that could review this job is both strong and proven. A private job knows
    local models only, so there strength is not asked for.
    """
    private = str(job.get("privacy") or "private") == "private"

    def settles(candidate: dict[str, Any]) -> bool:
        return (private or is_strong_reviewer(candidate)) and not _is_unproven_route(curator, candidate)

    if settles(route):
        return True
    authors = author_models(curator, job)
    all_routes = list(curator.catalog.routes())
    household = household_chat_models()
    store = getattr(curator, "store", None)
    useless = useless_reviewers(store) if (not private and store is not None) else set()
    probe_states = curator._probe_states(all_routes) if hasattr(curator, "_probe_states") else {}

    def _is_eligible_other(other: dict[str, Any]) -> bool:
        if not bool(other.get("free")) or other.get("enabled") is False:
            return False
        native = _native_id(other)
        if not native or native in authors:
            return False
        is_local = str(other.get("privacy_class") or "") == "local"
        if private and not is_local:
            return False
        if is_local and household is not None and native.split("/", 1)[-1] not in household:
            return False
        if not private and not is_local and native in useless:
            return False
        state = probe_states.get(str(other.get("id") or ""))
        if state is not None:
            state_name = str(state.tool_state or state.text_state or "unknown")
            if state_name in _UNHEALTHY_PROBE_STATES:
                return False
        return settles(other)

    return not any(_is_eligible_other(other) for other in all_routes)


def select_reviewer_route(curator: Any, job: dict[str, Any]) -> dict[str, Any] | None:
    """Pick the highest-rated healthy route different from the worker model.

    Backwards-compatible wrapper around :func:`rank_reviewer_routes` returning
    the single top candidate (or ``None``).
    """
    ranked = rank_reviewer_routes(curator, job, limit=1)
    return ranked[0] if ranked else None


def _git_dir_for(worktree: str, repo_dir: str | None) -> str | None:
    """The effective git directory: the worktree if it is a git dir, else repo_dir."""
    if worktree and Path(worktree).is_dir() and Path(worktree, ".git").exists():
        return worktree
    if repo_dir and Path(repo_dir).is_dir() and Path(repo_dir, ".git").exists():
        return repo_dir
    return repo_dir


def _run_git(cwd: str | None, *args: str, timeout: float = 60.0) -> str:
    """Run one read-only git command, returning stdout or '' on any failure."""
    if cwd is None:
        return ""
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=cwd,
            capture_output=True,
            text=True, errors="replace",
            timeout=timeout,
        )
        if result.returncode == 0:
            return result.stdout
    except (OSError, subprocess.SubprocessError):
        pass
    return ""


def _can_read(git_dir: str, commit_sha: str) -> bool:
    """Whether git can read the commit at all: an empty change and a failed git call look alike."""
    return bool(_run_git(git_dir, "rev-parse", "--verify", "--quiet", f"{commit_sha}^{{commit}}"))


#: Hard limit for one prompt: it travels as one command argument, and Linux
#: refuses arguments of 128 KiB and more (Dec 2026: every larger job failed all
#: its reviews with a bare OSError, so none could be approved).
PROMPT_MAX_BYTES = 120_000

# Regex patterns for finding test function names in Python and JS/TS files
_TEST_PATTERNS = [
    re.compile(r"\bdef\s+(test[_a-zA-Z0-9]*)\s*\("),  # Python test functions
    re.compile(r"\b(?:it|test)\s*\(\s*['\"`]([^'\"]+)['\"`]", re.MULTILINE),  # JS/TS test/it blocks
]


#: Current file being read while walking a unified diff: `diff --git a/X b/Y`.
_DIFF_FILE_RE = re.compile(r'^diff --git a/(?P<old>\S+) b/(?P<new>\S+)$')

#: A hide declaration inside a CSS rule.
_CSS_HIDE_DECL_RE = re.compile(r"(?:display\s*:\s*none|visibility\s*:\s*hidden)", re.IGNORECASE)

#: The hunk header `@@ -a,b +c,d @@ <context>`; the context names the enclosing rule.
_HUNK_HINT_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@\s*(.*)$")


def _diff_file_of(line: str) -> str | None:
    """The new-side path of a `diff --git` header line, or None."""
    match = _DIFF_FILE_RE.match(line.strip())
    return match.group("new") if match else None


def _is_css(path: str) -> bool:
    return path.endswith((".css", ".scss", ".sass", ".less"))


def find_lost_tests(git_diff: str, base_sha: str = "", target: str = "", *, cwd: str | None = None) -> list[str]:
    """Abilities the diff removed or hid, computed from the diff alone.

    Two kinds of entries, prefixed so the reviewer can tell them apart:

    - ``test: <name>`` for a test that was removed by this diff and added back
      nowhere in it (Python ``def test_...``, JavaScript/TypeScript ``it(``/
      ``test(`` names). A test that only moved to another file is added again
      in the same diff, so it is not lost.
    - ``hidden: <selector> (file)`` for a ``display: none`` or
      ``visibility: hidden`` rule in a CSS file that this diff added. Context
      lines only supply the enclosing selector; a hide declaration that was
      already there before the diff is never reported.

    Everything is read from the diff text itself, with no model and no extra
    git call, so a large diff costs well under a second. ``base_sha``,
    ``target`` and ``cwd`` are accepted for call symmetry and unused.
    """
    lost: set[str] = set()
    removed: set[str] = set()
    current_file: str | None = None
    selector: str | None = None
    added_hide = False
    hunk_hint = ""

    def flush_rule() -> None:
        """Emit the rule that just ended when this diff added its hide declaration."""
        nonlocal selector, added_hide
        if added_hide and selector:
            lost.add(f"hidden: {selector} ({current_file or ''})")
        selector = None
        added_hide = False

    for line in git_diff.splitlines():
        if line.startswith("diff --git "):
            flush_rule()
            hunk_hint = ""
            current_file = _diff_file_of(line)
            continue
        if line.startswith("@@"):
            flush_rule()
            hint = _HUNK_HINT_RE.match(line)
            hunk_hint = hint.group(1).strip() if hint else ""
            continue
        if line.startswith(("index ", "--- ", "+++ ")):
            continue
        path = current_file or ""
        if line.startswith("+"):
            content = line[1:]
            for pattern in _TEST_PATTERNS:
                match = pattern.search(content)
                if match:
                    removed.discard(match.group(1))
            if not _is_css(path):
                continue
            opening = re.match(r"(?:^|})\s*([^{]+?)\s*\{", content)
            if opening:
                flush_rule()
                selector = " ".join(opening.group(1).split())
                added_hide = bool(_CSS_HIDE_DECL_RE.search(content))
            elif _CSS_HIDE_DECL_RE.search(content):
                # A hide declaration added to the rule open in this hunk. The
                # selector can sit on a context line, on an earlier added
                # line, or above the hunk: the header hint names it then.
                if selector is None:
                    hint = hunk_hint.rstrip("{").strip()
                    selector = " ".join(hint.split()) or (Path(path).name or path)
                added_hide = True
            elif content.strip() == "}":
                flush_rule()
        elif line.startswith("-"):
            content = line[1:]
            for pattern in _TEST_PATTERNS:
                match = pattern.search(content)
                if match:
                    removed.add(match.group(1))
        elif line.startswith(" ") and _is_css(path):
            content = line[1:]
            opening = re.match(r"(?:^|})\s*([^{]+?)\s*\{", content)
            if opening:
                # Context opens the next rule: a hide declaration inside it
                # predates this diff, so it is never reported on its own.
                flush_rule()
                selector = " ".join(opening.group(1).split())
            elif content.strip() == "}":
                flush_rule()
    flush_rule()

    lost.update(f"test: {name}" for name in removed)
    return sorted(lost)


def bounded_diff(diff: str, base: str, target: str, limit: int = DIFF_MAX_CHARS) -> str:
    """The diff within ``limit``, small files first, and how to read what is left out.

    Cutting at a fixed place would hide whole files without a word. The reviewer
    runs in the job's folder, so it gets the command for each file left out.
    """
    if len(diff) <= limit:
        return diff
    parts = [part for part in re.split(r"(?m)^(?=diff --git )", diff) if part.strip()]
    kept: set[int] = set()
    used = 0
    for index in sorted(range(len(parts)), key=lambda i: len(parts[i])):
        if used + len(parts[index]) > limit:
            break
        kept.add(index)
        used += len(parts[index])
    left_out = []
    for index, part in enumerate(parts):
        if index not in kept:
            head = part.splitlines()[0]
            name = head.rsplit(" b/", 1)[-1].strip('"')
            left_out.append(f"git diff {base} {target} -- {shlex.quote(name)}   # {part.count(chr(10))} lines")
    listed = left_out[:60]
    if len(left_out) > len(listed):
        listed.append(f"... and {len(left_out) - len(listed)} more: git diff --stat {base} {target}")
    return (
        "".join(parts[index] for index in sorted(kept))
        + "\n\nNOT SHOWN ABOVE because of their size. Read each with its command before you decide; never approve"
        " what you did not read. Only read: change no file.\n" + "\n".join(listed)
    )


def _belongs_with(path: str) -> str:
    """The name a file and its tests share: ``curator/x.py``, ``tests/test_x.py`` and ``tests/test_curator_x.py``."""
    name = Path(path).name
    name = re.sub(r"\.(test|spec)(?=\.)", "", name)
    name = re.sub(r"^test_(curator_)?", "", name)
    return name.split(".", 1)[0]


def files_in_diff(diff: str) -> list[str]:
    """The changed files of a diff, by their new name."""
    return [head.rsplit(" b/", 1)[-1].strip('"') for head in re.findall(r"(?m)^diff --git .*$", diff)]


def split_for_review(diff: str, base: str, target: str, limit: int = DIFF_MAX_CHARS) -> list[dict[str, Any]]:
    """A change too large for one review as parts that each fit one; ``[]`` when it fits as it is.

    A file stays with its tests. A single file that is too large on its own is read by the reviewer in the job's
    folder (:func:`bounded_diff` gives the command). ``key`` changes when the text of the part does.
    """
    if len(diff) <= limit:
        return []
    groups: dict[str, list[str]] = {}
    for block in re.split(r"(?m)^(?=diff --git )", diff):
        if block.strip():
            groups.setdefault(_belongs_with((files_in_diff(block) or [""])[0]), []).append(block)
    texts: list[str] = []
    for blocks in groups.values():
        text = "".join(blocks)
        if texts and len(texts[-1]) + len(text) <= limit:
            texts[-1] += text
        else:
            texts.append(text)
    every = files_in_diff(diff)
    parts = []
    for text in texts:
        files = files_in_diff(text)
        parts.append({"key": hashlib.sha256(text.encode()).hexdigest(), "diff": bounded_diff(text, base, target, limit),
                      "files": files, "other_files": [f for f in every if f not in files]})
    return parts if len(parts) > 1 else []


def _norm_issue_path(path: str) -> str:
    """Normalize a file path from an AI review issue for part matching."""
    cleaned = str(path or "").strip().strip("`'\"").replace("\\", "/")
    if cleaned.startswith(("a/", "b/")):
        cleaned = cleaned[2:]
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return re.sub(r":\d+(?::\d+)?$", "", cleaned)


def filter_part_issues(verdict: dict[str, Any], part: dict[str, Any] | None) -> dict[str, Any]:
    """Drop split-review issues targeting files reviewed in other parts.

    When a large diff is split into parts, each reviewer sees the full brief
    but only one slice of the diff. Reviewers sometimes report requirements
    for files in ``other_files`` as missing or unfixed because those files are
    not in this part. Discard those out-of-part issues; if none remain on a
    ``needs_fixes`` or ``rejected`` verdict (and no lessons were broken),
    treat this part as approved.
    """
    if not part:
        return verdict
    issues = verdict.get("issues") or []
    if not issues:
        return verdict
    part_files = {_norm_issue_path(p) for p in (part.get("files") or []) if p}
    other_files = {_norm_issue_path(p) for p in (part.get("other_files") or []) if p} - part_files
    if not other_files:
        return verdict

    def _belongs_to_other_part(raw_file: str) -> bool:
        norm = _norm_issue_path(raw_file)
        if not norm or norm in part_files:
            return False
        if norm in other_files:
            return True
        if any(p.endswith("/" + norm) for p in part_files):
            return False
        return any(o.endswith("/" + norm) for o in other_files)

    kept = [issue for issue in issues if not _belongs_to_other_part(str(issue.get("file") or ""))]
    dropped = len(issues) - len(kept)
    if dropped == 0:
        return verdict
    updated = dict(verdict)
    updated["issues"] = kept
    if not kept and updated.get("verdict") in ("needs_fixes", "rejected") and not (updated.get("lessons_broken") or []):
        updated["verdict"] = "approved"
        note = f"(Dropped {dropped} out-of-part finding(s) targeting files reviewed in other parts.)"
        prev = str(updated.get("summary") or "").strip()
        updated["summary"] = f"{prev} {note}".strip()
    return updated


def lost_in_part(lost: Sequence[str], diff: str, files: Sequence[str]) -> list[str]:
    """The lost entries that the changes to these files took away."""
    blocks = [b for b in re.split(r"(?m)^(?=diff --git )", diff) if (files_in_diff(b) or [""])[0] in files]
    removed_or_hidden = "\n".join(blocks)
    return [entry for entry in lost if all(word in removed_or_hidden for word in _lost_key(entry))]


def collect_review_context(
    worktree: str,
    base_sha: str,
    brief_path: str,
    report_path: str | None = None,
    *,
    commit_sha: str | None = None,
    repo_dir: str | None = None,
    checks: list[dict[str, Any]] | None = None,
    part: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Read the brief, the committed diff, recent commits, and the worker report.

    The effective git directory is ``worktree`` when it exists and is a git dir,
    otherwise ``repo_dir`` (a repo copy in CURATOR_WORKTREE_ROOTS containing
    ``commit_sha``). When ``base_sha`` is empty or the diff is empty and
    ``commit_sha`` is present, fall back to ``git show --patch <commit_sha>`` so
    we never send an empty diff with ``..HEAD`` to the LLM. ``part`` (:func:`split_for_review`) shows only that part.
    """
    brief = ""
    try:
        brief = Path(brief_path).read_text(encoding="utf-8")[:BRIEF_MAX_CHARS]
    except OSError:
        brief = ""

    git_dir = _git_dir_for(worktree, repo_dir)
    target = commit_sha or "HEAD"
    diff = ""
    log = ""

    if base_sha and base_sha != target and git_dir is not None:
        folder = git_dir

        def git(*args: str) -> str | None:
            try:
                result = subprocess.run(["git", *args], cwd=folder, capture_output=True, text=True, errors="replace", timeout=60.0)
            except (OSError, subprocess.SubprocessError):
                return None
            return result.stdout if result.returncode == 0 else None

        diff = _run_git(git_dir, "diff", comparison_point(git, base_sha, target), target)
        own = own_commits(git, base_sha, target)
        log = _run_git(git_dir, "log", "--oneline", "--no-walk", *own) if own else ""

    # Never send an empty diff with '..HEAD' to the LLM: fall back to the
    # committed patch when base_sha is empty or the diff came back empty.
    if (not base_sha or not diff) and commit_sha and git_dir is not None:
        diff = _run_git(git_dir, "show", "--patch", "--no-color", commit_sha)
        log = _run_git(git_dir, "log", "-1", "--oneline", commit_sha)

    report: dict[str, Any] = {}
    if report_path:
        try:
            loaded = json.loads(Path(report_path).read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                report = loaded
        except (OSError, ValueError):
            report = {}

    # Lines that say tests failed or did not run: they belong in the prompt.
    test_failure_flags = detect_test_failure_in_report(report)

    # Find lost tests (tests that existed before and exist nowhere now)
    comparison_sha = base_sha or f"{target}~1"
    lost_tests = find_lost_tests(diff, comparison_sha, target, cwd=git_dir) if git_dir else []

    return {
        "brief": brief,
        "diff": part["diff"] if part else bounded_diff(diff, base_sha or f"{target}~1", target),
        "whole_diff": diff,
        "parts": split_for_review(diff, base_sha or f"{target}~1", target),
        "part": part,
        "log": log,
        "report": report,
        "base_sha": base_sha,
        "commit_sha": commit_sha or "",
        "test_failure_flags": test_failure_flags,
        "checks": checks or [],
        "lost": lost_in_part(lost_tests, diff, part["files"]) if part else lost_tests,
        "unreadable": not diff and bool(commit_sha) and git_dir is not None and not _can_read(git_dir, str(commit_sha)),
    }


_TEST_PATH = re.compile(r"^\+\+\+ b/(?:.*/)?(?:tests?|e2e|__tests__)/|^\+\+\+ b/.*(?:\.(?:spec|test)\.\w+|/test_\w+\.py)$", re.MULTILINE)

# Three jobs in a row handed in passing tests that opened the first tab four times over, or read an empty page.
TESTS_BLOCK = (
    "## Do the tests reach what they name\n"
    "A passing test proves nothing when it looks at the wrong place. For each new or changed test, read the code it"
    " runs and answer: does it really open every page, tab, view or case it names, and does it check that it arrived;"
    " does the invented server data have the fields the code reads, so the page is filled and not empty; does an"
    " exception list, a skip or a caught error hide a fault; would it fail without the change. A no is a high"
    " finding: name the test and what it really looks at.\n\n"
)


def build_review_prompt(ctx: dict[str, Any]) -> str:
    """Ask the reviewer for strict JSON only: verdict, summary, issues."""
    test_failure_flags = ctx.get("test_failure_flags") or []
    flags_block = "\n".join(f"- {flag}" for flag in test_failure_flags) if test_failure_flags else "none flagged"
    checks = ctx.get("checks") or []
    checks_block = ""
    if checks:
        checks_block = "## Project checks\n"
        for check in checks:
            name = check.get("name", "unnamed")
            passed = check.get("passed")
            seconds = check.get("seconds", 0)
            result_status = "passed" if passed is True else ("failed" if passed is False else "unavailable")
            checks_block += f"- **{name}**: {result_status} ({seconds}s)\n"
        checks_block += "\n"

    part = ctx.get("part")
    part_block = ""
    if part:
        own_listing = "\n".join(f"- {name}" for name in (part.get("files") or [])[:60])
        other_listing = "\n".join(f"- {name}" for name in (part.get("other_files") or [])[:60])
        part_block = (
            "## Only a part of a larger change\n"
            "The change is too large for one review and was split into parts. Judge ONLY the files shown in the diff"
            " below. Other reviewers are reviewing the remaining files in separate parts, so NEVER report an issue for"
            " any file in the other-parts list below, and NEVER claim a brief requirement for those other files is"
            " missing or unfixed.\n"
            f"Files in THIS part:\n{own_listing}\n\n"
            f"Files in OTHER parts (do NOT report issues against these):\n{other_listing}\n\n"
        )

    # Build lost tests warning block
    lost = ctx.get("lost") or []
    lost_block = ""
    if lost:
        lost_block = "## Lost tests\n"
        lost_block += "Each entry must be justified by the task, otherwise it is a high finding; "
        lost_block += "a feature is repaired, never taken out or hidden to pass a test.\n"
        for test_name in lost:
            lost_block += f"- {test_name}\n"
        lost_block += "\n"

    prompt = (
        "You are an independent reviewer. Review the committed diff against the brief below.\n"
        "Reply with STRICT JSON only and nothing else:\n"
        "{\n"
        "  \"verdict\": \"approved\" | \"needs_fixes\" | \"rejected\",\n"
        "  \"summary\": \"<concise 1-2 sentences>\",\n"
        "  \"issues\": [{\"severity\": \"high\"|\"medium\"|\"low\", \"file\": \"<path>\", \"detail\": \"<exact bug and required fix>\"}]\n"
        "}\n"
        "Lines that differ only in layout, in files the brief does not ask to reformat, are a medium issue: the fix is"
        " to put them back as they were. Exception: NEVER demand reverting a font-size, wrapping, or responsive"
        " visibility/layout change that is required to pass a project or browser/layout check (such as a 12px"
        " minimum label size, preventing clipped text, or preventing overlapping controls); check the git log and"
        " test assertions before flagging any UI class change as unrequested.\n"
        "A branch that is behind the main branch is not an issue: it is merged with the newest one and tested again"
        " before it lands. Name a fault only when you have seen it in the files, never as something to confirm.\n\n"
        f"{part_block}"
        f"{TESTS_BLOCK if _TEST_PATH.search(ctx.get('diff') or '') else ''}"
        f"## Brief (truncated to {BRIEF_MAX_CHARS} chars)\n{ctx.get('brief', '')}\n\n"
        f"## Git diff {ctx.get('base_sha', '')}..{ctx.get('commit_sha', 'HEAD')}\n{ctx.get('diff', '')}\n\n"
        f"## Git log\n{ctx.get('log', '')}\n\n"
        f"## Test-failure signals from the worker report\n{flags_block}\n\n"
        f"{checks_block}"
        f"{lost_block}"
        f"## Worker report\n{json.dumps(ctx.get('report', {}), sort_keys=True)}\n"
    )
    # Before the brief: a long diff cuts the end of the prompt off.
    prompt = prompt.replace("\n\n## Brief ", f"{ctx.get('lessons', '')}\n\n## Brief ", 1)
    raw = prompt.encode("utf-8")
    if len(raw) <= PROMPT_MAX_BYTES:
        return prompt
    return (
        raw[:PROMPT_MAX_BYTES].decode("utf-8", errors="ignore")
        + "\n\nCUT HERE. Read the rest in this folder with git diff before you decide."
    )


VERDICT_FORM = (
    '{"verdict": "approved" | "needs_fixes" | "rejected" | "unclear", "summary": "<1-2 sentences>",'
    ' "issues": [{"severity": "high"|"medium"|"low", "file": "<path>", "detail": "<bug and required fix>"}]}'
)


def build_restate_prompt(review: str) -> str:
    """Ask for the JSON form of a review that was written as prose."""
    return (
        "Below is a finished code review. Restate it as STRICT JSON only, nothing else. Add no finding and drop none."
        " If the review reaches no clear decision, use \"unclear\" as the verdict.\n"
        f"{VERDICT_FORM}\n\n## Review\n{review.strip()[-RESTATE_MAX_CHARS:]}\n"
    )


def build_finish_prompt() -> str:
    """For the reviewer that read the work and stopped without a verdict."""
    return (
        "You stopped before giving the verdict of this review. Give it now, from what you have read so far; start no"
        " long test run. If you have seen too little to judge, use \"unclear\". STRICT JSON only, nothing else:\n"
        + VERDICT_FORM
    )


def _lost_key(entry: str) -> list[str]:
    """The words a review must contain to have mentioned this lost entry.

    ``test: <name>`` needs the test name. ``hidden: <selector> (<file>)``
    needs the selector and the file, so a one-letter selector cannot be
    matched by accident.
    """
    text = entry.strip()
    if text.startswith("test:"):
        return [text[len("test:"):].strip()]
    if text.startswith("hidden:"):
        rest = text[len("hidden:"):].strip()
        match = re.match(r"(?P<selector>.*?)\s*\((?P<file>[^()]+)\)\s*$", rest)
        if match:
            return [match.group("selector").strip(), match.group("file").strip()]
        return [rest]
    return [text]


def verdict_mentions_lost(verdict: dict[str, Any], lost: Sequence[str]) -> list[str]:
    """Which entries of ``lost`` the review never names.

    The summary and every issue are read together: naming the lost test or
    the hidden selector where one of them is argued about is enough.
    """
    said = str(verdict.get("summary") or "")
    for issue in verdict.get("issues") or []:
        said += "\n" + str(issue.get("file") or "") + "\n" + str(issue.get("detail") or "")
    return [entry for entry in lost if not all(word and word in said for word in _lost_key(entry))]


def build_lost_mention_prompt(lost: Sequence[str]) -> str:
    """Ask the same reviewer once more about the abilities its review left out."""
    listing = "\n".join(f"- {entry}" for entry in lost)
    return (
        "Your review does not mention every ability this diff removed or hid:\n"
        f"{listing}\n\n"
        "Each entry above must be justified by the task, otherwise it is a high finding:"
        " a feature is repaired, never taken out or hidden to pass a test."
        " Answer again with the whole verdict, STRICT JSON only, nothing else,"
        " and name every entry in the summary or in an issue:\n" + VERDICT_FORM
    )


def build_takeover_prompt() -> str:
    """For the next reviewer, in the session of one that could not go on."""
    return (
        "The reviewer before you in this session could not go on. Continue the review from the first message: what was"
        " read above need not be read again, but judge for yourself and check whatever is still open. End with the"
        " verdict as STRICT JSON only, nothing else:\n" + VERDICT_FORM
    )


def parse_review_verdict(raw_output: str) -> dict[str, Any]:
    """Extract a review verdict from raw output, handling fences and prose.

    Fails closed to ``verdict='unparseable'`` so junk output never falsely
    approves a job.
    """
    text = raw_output or ""
    start = text.find("{")
    end = text.rfind("}")
    candidate = text[start : end + 1] if start != -1 and end != -1 and end > start else text
    # Prose, tool output or code around the verdict can hold braces of its own,
    # so look for the last complete object that has a verdict.
    decoder = json.JSONDecoder()
    position = start
    while position != -1:
        try:
            found, stop = decoder.raw_decode(text, position)
        except ValueError:
            position = text.find("{", position + 1)
            continue
        if isinstance(found, dict) and "verdict" in found:
            candidate = text[position:stop]
        position = text.find("{", stop)

    # Strip markdown fences like ```json ... ```.
    cleaned = candidate.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else cleaned
    if cleaned.endswith("```"):
        cleaned = cleaned.rsplit("\n", 1)[0] if "\n" in cleaned else cleaned

    verdict = "unparseable"
    summary = ""
    issues: list[dict[str, Any]] = []
    broken: Any = []
    try:
        data = json.loads(cleaned)
        if isinstance(data, dict):
            verdict = str(data.get("verdict") or "unparseable")
            if verdict not in {"approved", "needs_fixes", "rejected"}:
                verdict = "unparseable"
            summary = str(data.get("summary") or "")
            broken = data.get("lessons_broken")
            raw_issues = data.get("issues") or []
            if isinstance(raw_issues, list):
                for item in raw_issues:
                    if not isinstance(item, dict):
                        continue
                    severity = str(item.get("severity") or "low")
                    if severity not in {"high", "medium", "low"}:
                        severity = "low"
                    issues.append(
                        {
                            "severity": severity,
                            "file": str(item.get("file") or ""),
                            "detail": str(item.get("detail") or ""),
                        }
                    )
    except ValueError:
        verdict = "unparseable"

    return {
        "verdict": verdict,
        "summary": summary,
        "issues": issues,
        "lessons_broken": broken if isinstance(broken, list) else [],
    }


def _sort_findings_by_severity(issues: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort findings by severity, highest first.

    Severity order (high to low): critical, high, medium, low, info.
    Unknown severities are placed after known ones.
    """
    severity_order = {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}
    def severity_key(issue: dict[str, Any]) -> tuple[int, str]:
        s = (issue.get("severity") or "info").lower()
        return (severity_order.get(s, 5), issue.get("file", "") or "")
    return sorted(issues, key=severity_key)


def _unwrap_original_brief(text: str) -> str:
    """Strip nested '# AI fixup brief' wrappers so fixup rounds do not stack stale demands."""
    current = text.strip()
    marker = "\n## Original brief\n"
    tail_marker = "\n## Instructions\n"
    while current.startswith("# AI fixup brief") and marker in current:
        after = current.split(marker, 1)[1]
        if tail_marker in after:
            # Strip the trailing Instructions block belonging to this wrapper.
            after = after.rsplit(tail_marker, 1)[0]
        current = after.strip()
    return current


def build_fixup_brief(job: dict[str, Any], reviewer_model: str, verdict: dict[str, Any]) -> str:
    """Write a crisp ASCII markdown fixup brief citing the original brief and every issue.

    Findings are written as numbered points, most serious first, all of them.
    The step loop hands them over three at a time in one session; no finding is
    dropped. The numbered points come before "## Original brief" so the step
    splitter counts only the findings, not the original brief's old numbers.
    """
    issues = verdict.get("issues") or []
    sorted_issues = _sort_findings_by_severity(issues)
    lines: list[str] = []
    lines.append("# AI fixup brief")
    lines.append("")
    lines.append(f"Reviewer: {reviewer_model}")
    lines.append(f"Verdict: {verdict.get('verdict')}")
    lines.append(f"Summary: {verdict.get('summary')}")
    lines.append("")

    if not issues:
        lines.append("## Issues to fix")
        lines.append("No issues were noted.")
        lines.append("")
    else:
        # All findings as numbered points, most serious first. A new verdict
        # comes from a new review of the current code, so every finding in it
        # is still open and must appear in the brief. The step loop hands them
        # over a step's worth at a time in one session; none is dropped.
        for index, issue in enumerate(sorted_issues, start=1):
            lines.append(
                f"{index}. [{issue.get('severity')}] {issue.get('file')}: {issue.get('detail')}"
            )
        lines.append("")

    lines.append("## Original brief")
    brief = job.get("brief") or ""
    if not brief:
        brief_path = job.get("brief_path") or ""
        if brief_path:
            try:
                brief = Path(brief_path).read_text(encoding="utf-8")
            except OSError:
                brief = ""
    brief = _unwrap_original_brief(brief)
    lines.append(brief[:BRIEF_MAX_CHARS])
    lines.append("")
    lines.append("## Instructions")
    lines.append("- Keep all prior commits; do not rewrite history.")
    lines.append("- Fix ONLY the issues listed above.")
    lines.append("- If a finding contradicts a passing project or browser/layout check, keep the fix that passes the check and explain the conflict in your report instead of ping-ponging.")
    lines.append("- Re-run the project's tests after each fix.")
    lines.append("- Commit the fixes on this worktree and push to its branch.")
    lines.append("")
    return "\n".join(lines) + "\n"


def write_fixup_brief(job: dict[str, Any], reviewer_model: str, verdict: dict[str, Any], path: str | Path) -> Path:
    """Persist a fixup brief and return its path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_fixup_brief(job, reviewer_model, verdict), encoding="utf-8")
    return path
