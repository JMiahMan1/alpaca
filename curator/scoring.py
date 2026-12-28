"""Versioned capability observations, normalization, decay, and ranking.

Raw evidence is normalized within its own dated snapshot, so an Elo is never
compared with a pass rate or another site's Elo. Missing evidence stays
unknown, never zero. The ranker filters hard constraints first and then applies
a versioned utility; cost is a hard ceiling and paid routes are a separate
lower-priority tier, not a small penalty a strong model can overcome.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from .store import Store, iso_to_epoch, new_id, utc_now_iso

SCORING_VERSION = 1
PRIOR_WEIGHT = 2.0
PRIOR_SCORE = 50.0
SOURCE_WEIGHT_CAP = 0.5  # one source family may carry at most half the weight
ESTABLISHED_CONFIDENCE = 0.5

# Provider prefixes for extracting family from native_id
# Shared by scoring.family_of_route and roster for stealth detection
_PROVIDER_PREFIXES = ("opencode/", "openrouter/", "nvidia/", "google/", "orcarouter/",
                       "cohere/", "cline-pass/", "cloudflare-workers-ai/", "local/")

# The seven public kinds. ``small_fix`` is a routing feature, not an eighth kind.
KINDS = (
    "frontend_ui",
    "backend_agentic",
    "tests_ci",
    "reasoning_planning",
    "vision_research",
    "long_context",
    "writing",
)

# Source reliability and half-life in days, versioned configuration.
SOURCES: dict[str, dict[str, Any]] = {
    "public_leaderboard": {"reliability": 1.0, "half_life_days": 120, "required_samples": 1},
    "alpaca_benchmark": {"reliability": 1.0, "half_life_days": 90, "required_samples": 1},
    "job_outcome": {"reliability": 0.9, "half_life_days": 45, "required_samples": 3},
}

# Dated provisional priors from section 5.1 (2026-12-02). They are priors, not
# permanent hard-coded ranks: an importer replaces them with verified snapshots.
SEED_OBSERVATIONS: tuple[dict[str, Any], ...] = (
    {"family": "deepseek-v4.1-flash", "kind": "frontend_ui", "source_type": "public_leaderboard",
     "source_id": "webdev-arena", "source_date": "2026-12-02", "raw_value": 1664.0, "sample_size": 1},
    {"family": "kimi-k3", "kind": "frontend_ui", "source_type": "public_leaderboard",
     "source_id": "webdev-arena", "source_date": "2026-12-02", "raw_value": 1656.0, "sample_size": 1},
    {"family": "glm-5.3", "kind": "frontend_ui", "source_type": "public_leaderboard",
     "source_id": "webdev-arena", "source_date": "2026-12-02", "raw_value": 1622.0, "sample_size": 1},
    {"family": "flint", "kind": "backend_agentic", "source_type": "public_leaderboard",
     "source_id": "cursorbench", "source_date": "2026-12-02", "raw_value": 1640.0, "sample_size": 1},
    {"family": "deepseek-v4.1-flash", "kind": "backend_agentic", "source_type": "public_leaderboard",
     "source_id": "swe-bench-pro", "source_date": "2026-12-02", "raw_value": 1608.0, "sample_size": 1},
    {"family": "flint", "kind": "tests_ci", "source_type": "public_leaderboard",
     "source_id": "swe-bench-pro", "source_date": "2026-12-02", "raw_value": 1632.0, "sample_size": 1},
    {"family": "nemotron-3-ultra", "kind": "reasoning_planning", "source_type": "public_leaderboard",
     "source_id": "webdev-arena", "source_date": "2026-12-02", "raw_value": 1660.0, "sample_size": 1},
    {"family": "nemotron-3-ultra", "kind": "long_context", "source_type": "public_leaderboard",
     "source_id": "webdev-arena", "source_date": "2026-12-02", "raw_value": 1680.0, "sample_size": 1},
)

# Strength order per kind among the free routes, as family substrings. Position
# zero is the strongest. Used for candidate ordering and for focus mode.
STRENGTH_ORDER: dict[str, tuple[str, ...]] = {
    "frontend_ui": ("deepseek-v4.1-flash", "kimi-k3", "glm-5.3", "gemini", "nemotron", "flint", "north-mini"),
    "backend_agentic": ("flint", "deepseek-v4.1-flash", "glm-5.3", "kimi-k3", "north-mini", "gemini"),
    "tests_ci": ("flint", "deepseek-v4.1-flash", "glm-5.3", "north-mini", "kimi-k3"),
    "reasoning_planning": ("nemotron-3-ultra", "deepseek-v4.1-flash", "glm-5.3", "gemini"),
    "long_context": ("nemotron-3-ultra", "deepseek-v4.1-flash", "gemini", "glm-5.3"),
    "writing": ("deepseek-v4.1-flash", "gemini", "glm-5.3", "kimi-k3"),
    "vision_research": ("nemotron-3.5-super-vl", "nemotron-3-super-vl", "vision", "vl"),
}

# Expected latency prior in seconds, used only as a tie-break and for focus
# mode ordering. Slow steps are a health signal, not a success score.
LATENCY_PRIOR_S = {
    "north-mini": 45.0,
    "flint": 180.0,
    "deepseek-v4.1-flash": 240.0,
    "glm-5.3": 300.0,
    "kimi-k3": 300.0,
    "nemotron": 300.0,
    "gemini": 120.0,
}


# Real-world evidence: how our own jobs went on each model. Public scores
# ranked a model first that thought for 30 minutes per small job while another
# finished jobs in 5 to 24 (Dec 2026); only our own attempts show that.
TRACK_WINDOW_DAYS = 30
#: Attempts ended by the provider, not the model: they say nothing about it.
TRACK_PROVIDER_CLASSES = frozenset({"paid_only", "capacity_limited", "rate_limited", "quota_exhausted", "unavailable"})
#: Expected minutes per finished job for a model with no finished jobs anywhere.
TRACK_DEFAULT_REFERENCE_MIN = 60.0
#: Utility points per minute faster or slower than the reference, and bounds.
TRACK_POINTS_PER_MIN = 0.2
TRACK_MIN_POINTS = -30.0
TRACK_MAX_POINTS = 15.0
#: How the work did in Curator's own review. Handing in quickly is worth
#: nothing when the work never passes (Dec 2026: the model started most often
#: handed in 47 results in two days and not one was approved).
REVIEW_PASSED = "ai_reviewed_committed"
REVIEW_FAILED = "ai_issues_found"
#: Utility points between a model whose work always passes and one whose never does.
REVIEW_POINTS = 60.0
#: Reviews the shared average counts for, so one or two verdicts decide little.
REVIEW_PRIOR_COUNT = 4


def track_key(native_id: str) -> str:
    """One name for a model across providers: last path part, no free suffix.

    ``openrouter/recursive/flint-v1.1:free`` and ``opencode/flint-v1.1-free``
    are the same model and share one record.
    """
    name = str(native_id or "").split(":")[0].rsplit("/", 1)[-1].lower()
    return name.removesuffix("-free")


@dataclass
class TrackRecord:
    """Minutes our jobs spent on one model and how many it finished."""

    key: str
    minutes: float = 0.0
    jobs: int = 0
    finished: int = 0
    #: Attempts the provider ended before the model could work (a fall-through
    #: the router had to route around). It says nothing about the model, so it
    #: never changes minutes, jobs, finished, or the ranking points.
    fallthroughs: int = 0
    #: Results this model handed in that Curator's reviewer judged, and approved.
    judged: int = 0
    passed: int = 0
    #: Attempts stopped because the model kept repeating the same tool call.
    loops: int = 0

    def expected_minutes(self, reference: float) -> float:
        """Minutes per finished job, smoothed toward ``reference`` like one more finish.

        A model that spent 30 minutes and finished nothing is not "30 minutes
        per job": the prior keeps one lucky or unlucky job from deciding.
        """
        return (self.minutes + reference) / (self.finished + 1)

    def as_dict(self, reference: float) -> dict[str, Any]:
        return {
            "model": self.key,
            "minutes": round(self.minutes, 1),
            "jobs": self.jobs,
            "finished": self.finished,
            "fallthroughs": self.fallthroughs,
            "loops": self.loops,
            "reviews_judged": self.judged,
            "reviews_passed": self.passed,
            "expected_minutes_per_finished_job": round(self.expected_minutes(reference), 1),
            "points": round(track_points(self, reference), 1),
        }


def job_track_record(store: Store, *, now_epoch: float | None = None,
                     window_days: int = TRACK_WINDOW_DAYS) -> dict[str, TrackRecord]:
    """Each model's record over finished attempts in the window, keyed by ``track_key``.

    An attempt that ended ``ok`` finished its job; every other ended attempt
    (stalled, looping, cancelled, failed verification) counts its minutes
    with no finish. Running attempts are left out. A provider refusal is not a
    mark against the model: it is tallied as a ``fallthrough`` and never adds
    minutes, jobs, or finishes.
    """
    now = now_epoch if now_epoch is not None else time.time()
    since = datetime.fromtimestamp(now - window_days * 86400, UTC).isoformat()
    rows = store.fetchall(
        "SELECT a.job_id, a.started_at, a.ended_at, a.error_class, r.native_id FROM attempts a"
        " JOIN routes r ON r.id = a.route_id WHERE a.started_at >= ? AND a.ended_at IS NOT NULL",
        (since,),
    )
    records: dict[str, TrackRecord] = {}
    jobs: dict[str, set[str]] = {}
    finished: dict[str, set[str]] = {}
    fallthroughs: dict[str, int] = {}
    for row in rows:
        key = track_key(row["native_id"])
        if row["error_class"] in TRACK_PROVIDER_CLASSES:
            # A provider refusal is a fall-through the router worked around. It
            # is counted per model, but only surfaces on a model that also has
            # real attempts, so a model the provider always refused gains no
            # track record and no ranking signal.
            fallthroughs[key] = fallthroughs.get(key, 0) + 1
            continue
        start, end = _parse_date(row["started_at"]), _parse_date(row["ended_at"])
        if start is None or end is None:
            continue
        record = records.setdefault(key, TrackRecord(key))
        record.minutes += max(0.0, (end - start).total_seconds() / 60.0)
        jobs.setdefault(key, set()).add(row["job_id"])
        if row["error_class"] == "ok":
            finished.setdefault(key, set()).add(row["job_id"])
        elif row["error_class"] == "looping":
            record.loops += 1
    for key, record in records.items():
        record.jobs = len(jobs.get(key, ()))
        record.finished = len(finished.get(key, ()))
        record.fallthroughs = fallthroughs.get(key, 0)
    _count_reviews(store, rows, records, since)
    return records


def _count_reviews(store: Store, attempts: Sequence[dict[str, Any]], records: dict[str, TrackRecord], since: str) -> None:
    """Credit each review verdict to the model that wrote the work, never to the reviewer.

    The writer is the last attempt that handed in (``ok``) before the verdict.
    """
    handed_in: dict[str, list[tuple[str, str]]] = {}
    for row in attempts:
        if row["error_class"] == "ok":
            handed_in.setdefault(row["job_id"], []).append((row["ended_at"], track_key(row["native_id"])))
    for review in store.fetchall(
        "SELECT job_id, decision, created_at FROM reviews WHERE created_at >= ? AND decision IN (?, ?)",
        (since, REVIEW_PASSED, REVIEW_FAILED),
    ):
        before = [entry for entry in handed_in.get(review["job_id"], ()) if entry[0] <= review["created_at"]]
        if not before:
            continue
        record = records.get(max(before)[1])
        if record is None:
            continue
        record.judged += 1
        record.passed += review["decision"] == REVIEW_PASSED


def review_reference(track: dict[str, TrackRecord]) -> float:
    """The share of all judged work that passed; one half before anything was judged."""
    judged = sum(record.judged for record in track.values())
    return sum(record.passed for record in track.values()) / judged if judged else 0.5


def review_points(record: TrackRecord | None, reference: float) -> float:
    """Utility points for how often a model's work passes review, against the average."""
    if record is None or not record.judged:
        return 0.0
    rate = (record.passed + REVIEW_PRIOR_COUNT * reference) / (record.judged + REVIEW_PRIOR_COUNT)
    return REVIEW_POINTS * (rate - reference)


def track_reference(track: dict[str, TrackRecord]) -> float:
    """The typical minutes per finished job: the median over models that finished any."""
    values = sorted(record.minutes / record.finished for record in track.values() if record.finished)
    if not values:
        return TRACK_DEFAULT_REFERENCE_MIN
    middle = len(values) // 2
    return values[middle] if len(values) % 2 else (values[middle - 1] + values[middle]) / 2


def track_points(record: TrackRecord | None, reference: float) -> float:
    """Utility points for a model's record: faster than typical gains, slower loses."""
    if record is None:
        return 0.0
    points = TRACK_POINTS_PER_MIN * (reference - record.expected_minutes(reference))
    return min(TRACK_MAX_POINTS, max(TRACK_MIN_POINTS, points))


#: Jobs a local model must have finished before its speed counts: one quick job proves nothing.
LOCAL_SPEED_MIN_FINISHED = 3


# Models that keep doing nothing (Dec 2026: one free model took jobs again and
# again, used its turns, and handed in no change, while the provider was fine).
#: How far back the no-work tally looks: recent behavior only.
NOWORK_WINDOW_DAYS = 7
#: Fewer determinate tries than this say "unknown", never a rate of 0.
NOWORK_MIN_TRIES = 3
#: A route that ends without handing in work at least this often, with enough
#: tries, goes to the end of the line for that kind of work.
NOWORK_MOSTLY_RATE = 0.5

#: Attempts that say nothing about the model: the provider, a person, or an
#: operator restart ended them, so they are neither a try with work nor one
#: without. Mirrors the provider/cooldown classes in :mod:`curator.router` plus
#: the classes recorded for orphaned attempts on shutdown (``close_orphaned_attempts``).
NOWORK_EXCLUDED_CLASSES = frozenset({
    "paid_only", "capacity_limited", "rate_limited", "quota_exhausted", "unavailable",
    "credit_error", "auth_error", "transport_error", "transport_error_exhausted",
    "slow_first_word", "too_large", "safety_blocked",
    "cancelled", "interrupted", "maintenance_stop", "needs_human", "unknown",
})
#: The one terminal class that by definition handed in nothing: the watchdog
#: ended the attempt with no commit and no worktree edit.
NOWORK_NO_PROGRESS_CLASS = "no_progress"


@dataclass
class NoWorkRecord:
    """Determinate tries for one route on one kind of work, and how many handed in nothing.

    ``tries`` counts only attempts with a determinate outcome: the model either
    finished the job (``ok``) or provably handed in no change. Attempts whose
    outcome cannot be read either way (stalled, looping, timed out) stay out,
    so the rate is never guessed.
    """

    route_id: str
    kind: str
    tries: int = 0
    no_work: int = 0
    #: True when the most recent determinate attempt finished its job: one
    #: success moves the route back up immediately.
    last_ok: bool = False

    @property
    def rate(self) -> float | str:
        """Share of tries that handed in no work; "unknown" with too few tries."""
        if self.tries < NOWORK_MIN_TRIES:
            return "unknown"
        return round(self.no_work / self.tries, 4)

    def as_dict(self) -> dict[str, Any]:
        return {
            "route_id": self.route_id,
            "kind": self.kind,
            "tries": self.tries,
            "no_work": self.no_work,
            "last_ok": self.last_ok,
            "rate": self.rate,
        }


def no_work_record(store: Store, *, now_epoch: float | None = None,
                   window_days: int = NOWORK_WINDOW_DAYS) -> dict[tuple[str, str], NoWorkRecord]:
    """Per route and kind: how often recent real attempts handed in no change.

    An attempt counts when it ended on its own (no provider fault, limit,
    person stop, maintenance, or restart) on a real work job (the seven public
    kinds; test runs and benchmarks are not kinds here). It is a no-work try
    when the job provably got no change from it: the no-progress watchdog
    ended it, or verification failed for lack of any commit since the job's
    base (a post-commit verification failure - which emits a VERIFICATION_FAILED
    event - is not a no-work try; the model did hand work in).
    """
    now = now_epoch if now_epoch is not None else time.time()
    since = datetime.fromtimestamp(now - window_days * 86400, UTC).isoformat()
    rows = store.fetchall(
        "SELECT a.id, a.job_id, a.route_id, a.started_at, a.ended_at, a.error_class, j.kind"
        " FROM attempts a JOIN jobs j ON j.id = a.job_id"
        " WHERE a.started_at >= ? AND a.ended_at IS NOT NULL",
        (since,),
    )
    kinds = set(KINDS)
    kept: list[dict[str, Any]] = []
    job_ids: set[str] = set()
    for row in rows:
        if row["error_class"] in NOWORK_EXCLUDED_CLASSES:
            continue
        if str(row["kind"] or "") not in kinds:
            continue
        kept.append(dict(row))
        job_ids.add(str(row["job_id"]))

    # One commit-verification fact per job: which attempts saw a VERIFICATION_FAILED
    # event. That event only exists when the model had committed work and the
    # verification of that work failed, so its attempts are not no-work tries.
    verified: dict[str, set[str]] = {}
    if job_ids:
        marks = ",".join("?" for _ in job_ids)
        for row in store.fetchall(
            "SELECT je.job_id, je.payload_json, je.created_at FROM job_events je"
            f" WHERE je.type='VERIFICATION_FAILED' AND je.job_id IN ({marks})",
            tuple(sorted(job_ids)),
        ):
            event_at = iso_to_epoch(str(row["created_at"] or ""))
            for attempt in kept:
                if attempt["job_id"] != row["job_id"] or attempt["error_class"] != "verification_failed":
                    continue
                ended = iso_to_epoch(str(attempt["ended_at"] or ""))
                if ended is None or event_at is None:
                    continue
                if event_at >= ended:
                    verified.setdefault(str(attempt["id"]), set()).add(str(row["job_id"]))

    records: dict[tuple[str, str], NoWorkRecord] = {}
    ordered = sorted(kept, key=lambda row: str(row["ended_at"]))
    for row in ordered:
        error_class = str(row["error_class"] or "")
        # Only determinate outcomes count: the model either finished the job
        # or provably handed in no change. stalled, looping and timeout are
        # left out because they prove neither.
        if error_class not in ("ok", NOWORK_NO_PROGRESS_CLASS, "verification_failed"):
            continue
        key = (str(row["route_id"]), str(row["kind"]))
        record = records.get(key)
        if record is None:
            record = records.setdefault(key, NoWorkRecord(route_id=key[0], kind=key[1]))
        record.tries += 1
        if error_class == NOWORK_NO_PROGRESS_CLASS:
            record.no_work += 1
        elif error_class == "verification_failed" and str(row["id"]) not in verified:
            # Exit zero or a failed check with no commit since the base: nothing handed in.
            record.no_work += 1
        record.last_ok = error_class == "ok"  # the newest try decides, not one good try days ago
    return records


# Models that keep repeating the same tool call (Dec 2026: free routes looped
# dozens of times over days while finishing almost nothing).
#: How far back the loop tally looks for routing demotion: recent behavior only.
LOOP_WINDOW_DAYS = 7
#: Fewer determinate tries (ok or looping) than this say "unknown", never 0.
LOOP_MIN_TRIES = 3
#: A route that ends looping at least this often, with enough tries, goes to
#: the end of the line behind clean routes.
LOOP_MOSTLY_RATE = 0.5
#: Consecutive clean finishes needed to clear a chronic-looper demotion so one
#: lucky tiny job does not immediately erase a streak of loops.
LOOP_RECOVERY_OK = 2
#: Continuous utility penalty cap and prior smoothing for partial loopers.
LOOP_MAX_PENALTY = 35.0
LOOP_PRIOR_COUNT = 2


@dataclass
class LoopRecord:
    """Determinate ok-vs-looping tries for one route over recent real work."""

    route_id: str
    tries: int = 0
    loops: int = 0
    #: Consecutive clean finishes at the newest end of the window.
    recent_ok_streak: int = 0

    @property
    def rate(self) -> float | str:
        """Share of determinate tries that ended looping; "unknown" with too few tries."""
        if self.tries < LOOP_MIN_TRIES:
            return "unknown"
        return round(self.loops / self.tries, 4)

    @property
    def demoted(self) -> bool:
        """True when recent evidence marks this route as a chronic looper."""
        return (
            isinstance(self.rate, float)
            and self.rate >= LOOP_MOSTLY_RATE
            and self.recent_ok_streak < LOOP_RECOVERY_OK
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "route_id": self.route_id,
            "tries": self.tries,
            "loops": self.loops,
            "recent_ok_streak": self.recent_ok_streak,
            "rate": self.rate,
            "demoted": self.demoted,
        }


def loop_record(
    store: Store,
    *,
    now_epoch: float | None = None,
    window_days: int = LOOP_WINDOW_DAYS,
) -> dict[str, LoopRecord]:
    """Per route: how often recent real work attempts ended in a tool-call loop.

    Only determinate ok-vs-looping attempts on real public kinds count.
    Provider faults, limits, cancelled/interrupted runs, and non-work kinds
    never count, and verification failures never dilute a route's loop rate.
    """
    now = now_epoch if now_epoch is not None else time.time()
    since = datetime.fromtimestamp(now - window_days * 86400, UTC).isoformat()
    rows = store.fetchall(
        "SELECT a.route_id, a.ended_at, a.error_class, j.kind"
        " FROM attempts a JOIN jobs j ON j.id = a.job_id"
        " WHERE a.started_at >= ? AND a.ended_at IS NOT NULL"
        " AND a.error_class IN ('ok', 'looping')"
        " ORDER BY a.ended_at ASC",
        (since,),
    )
    kinds = set(KINDS)
    records: dict[str, LoopRecord] = {}
    for row in rows:
        if str(row["kind"] or "") not in kinds:
            continue
        route_id = str(row["route_id"] or "")
        if not route_id:
            continue
        record = records.get(route_id)
        if record is None:
            record = records.setdefault(route_id, LoopRecord(route_id=route_id))
        record.tries += 1
        if str(row["error_class"]) == "looping":
            record.loops += 1
            record.recent_ok_streak = 0
        else:
            record.recent_ok_streak += 1
    return records


def loop_points(record: LoopRecord | None) -> float:
    """Continuous utility penalty for routes that loop on real work."""
    if record is None or record.tries < LOOP_MIN_TRIES or record.loops <= 0:
        return 0.0
    smoothed = record.loops / (record.tries + LOOP_PRIOR_COUNT)
    return -round(LOOP_MAX_PENALTY * smoothed, 3)


def minutes_to_approval(record: TrackRecord | None, reference: float, pass_rate: float) -> float:
    """Minutes until this model's work is approved: quick work that is sent back is not quick.

    A model without a record counts as a typical one.
    """
    if record is None:
        return reference / max(pass_rate, 0.05)
    rate = (record.passed + REVIEW_PRIOR_COUNT * pass_rate) / (record.judged + REVIEW_PRIOR_COUNT)
    return record.expected_minutes(reference) / max(rate, 0.05)


def local_is_faster(track: dict[str, TrackRecord], local_id: str, online_id: str) -> bool:
    """True when our own jobs show that the local model gets work approved sooner than the online one."""
    record = track.get(track_key(local_id))
    if record is None or record.finished < LOCAL_SPEED_MIN_FINISHED:
        return False
    reference, pass_rate = track_reference(track), review_reference(track)
    return minutes_to_approval(record, reference, pass_rate) < minutes_to_approval(
        track.get(track_key(online_id)), reference, pass_rate)


@dataclass
class Observation:
    """One dated capability observation for one model."""

    model_id: str
    kind: str
    source_type: str
    source_id: str = ""
    source_date: str = ""
    raw_value: float | None = None
    normalized_score: float | None = None
    sample_size: int = 1
    grader_version: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Score:
    model_id: str
    kind: str
    score: float
    confidence: float
    source_count: int
    scoring_version: int
    status: str  # provisional with one source family, established with two

    def as_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "kind": self.kind,
            "score": round(self.score, 3),
            "confidence": round(self.confidence, 3),
            "source_count": self.source_count,
            "scoring_version": self.scoring_version,
            "status": self.status,
        }


def _parse_date(value: str) -> datetime | None:
    for fmt in ("%Y-%m-%d", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(value[:19], fmt).replace(tzinfo=UTC)
        except (ValueError, TypeError):
            continue
    return None


def is_free_route(route: dict[str, Any]) -> bool:
    """True when the route is free or a free-tier route.

    A free-tier route belongs to an account listed in CURATOR_FREE_TIER_ACCOUNTS
    and is eligible as free although the catalog shows a list price. The flag
    survives catalog refresh and is kept distinct from ``free`` in the API.
    """
    return bool(route.get("free")) or bool(route.get("free_tier"))


def seed_observations(store: Store, family_index: dict[str, str], scoring_version: int = SCORING_VERSION) -> int:
    """Insert the dated provisional priors, once per model mapping."""
    inserted = 0
    for seed in SEED_OBSERVATIONS:
        model_id = family_index.get(seed["family"])
        if not model_id:
            continue
        existing = store.fetchone(
            "SELECT id FROM observations WHERE model_id=? AND kind=? AND source_id=? AND source_date=?",
            (model_id, seed["kind"], seed["source_id"], seed["source_date"]),
        )
        if existing:
            continue
        record_observation(
            store,
            model_id,
            seed["kind"],
            seed["source_type"],
            source_id=seed["source_id"],
            source_date=seed["source_date"],
            raw_value=seed["raw_value"],
            sample_size=seed["sample_size"],
            metadata={"provisional": True, "seeded": True},
        )
        inserted += 1
    return inserted


def record_observation(
    store: Store,
    model_id: str,
    kind: str,
    source_type: str,
    *,
    source_id: str = "",
    source_date: str = "",
    raw_value: float | None = None,
    normalized_score: float | None = None,
    sample_size: int = 1,
    grader_version: str = "",
    metadata: dict[str, Any] | None = None,
) -> str:
    if source_type not in SOURCES:
        raise ValueError(f"unknown source type: {source_type}")
    observation_id = new_id("obs")
    store.execute(
        "INSERT INTO observations (id, model_id, kind, source_type, source_id, source_date, raw_value,"
        " normalized_score, sample_size, grader_version, metadata_json, created_at)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            observation_id,
            model_id,
            kind,
            source_type,
            source_id,
            source_date,
            raw_value,
            normalized_score,
            sample_size,
            grader_version,
            json.dumps(metadata or {}, sort_keys=True),
            utc_now_iso(),
        ),
    )
    return observation_id


def normalize_snapshot(values: Sequence[float], value: float, *, higher_is_better: bool = True) -> float:
    """Percentile of one raw value against models in the same dated snapshot."""
    if not values:
        return PRIOR_SCORE
    pool = sorted(values, reverse=higher_is_better)
    better = sum(1 for other in pool if (other > value if higher_is_better else other < value))
    percentile = 100.0 * (1.0 - better / len(pool))
    if higher_is_better:
        return percentile
    return percentile


def observation_weight(observation: Observation, now_epoch: float) -> float:
    """w = source_reliability * recency * sample_confidence."""
    config = SOURCES[observation.source_type]
    source_date = _parse_date(observation.source_date)
    age_days = 0.0
    if source_date is not None:
        age_days = max(0.0, (now_epoch - source_date.timestamp()) / 86400.0)
    recency = 0.5 ** (age_days / config["half_life_days"])
    sample_confidence = min(1.0, observation.sample_size / config["required_samples"])
    return config["reliability"] * recency * sample_confidence


def compute_scores(
    store: Store,
    *,
    kind: str,
    now_epoch: float | None = None,
    scoring_version: int = SCORING_VERSION,
    model_ids: Iterable[str] | None = None,
) -> dict[str, Score]:
    """Combine observations with a neutral prior of 50 and cap each source family.

    Missing evidence remains unknown: a model with no observations for the kind
    is absent from the result, never scored zero.
    """
    now = now_epoch if now_epoch is not None else time.time()
    scoped = list(model_ids) if model_ids is not None else None
    rows = store.fetchall(
        "SELECT * FROM observations WHERE kind=? ORDER BY created_at", (kind,)
    )
    by_model: dict[str, list[Observation]] = {}
    for row in rows:
        observation = Observation(
            model_id=row["model_id"],
            kind=row["kind"],
            source_type=row["source_type"],
            source_id=row["source_id"] or "",
            source_date=row["source_date"] or "",
            raw_value=row["raw_value"],
            normalized_score=row["normalized_score"],
            sample_size=row["sample_size"] or 1,
            grader_version=row["grader_version"] or "",
            metadata=json.loads(row["metadata_json"] or "{}"),
        )
        if scoped is not None and observation.model_id not in scoped:
            continue
        by_model.setdefault(observation.model_id, []).append(observation)

    scores: dict[str, Score] = {}
    for model_id, observations in by_model.items():
        # Per source family: winsorize the raw value and cap the family weight.
        family_weights: dict[str, float] = {}
        family_values: dict[str, float] = {}
        for observation in observations:
            weight = observation_weight(observation, now)
            value = observation.normalized_score
            if value is None:
                value = observation.raw_value
            if value is None:
                continue
            value = min(100.0, max(0.0, float(value)))
            family = observation.source_type
            family_weights[family] = family_weights.get(family, 0.0) + weight
            family_values.setdefault(family, value)
        if not family_weights:
            continue
        total = sum(family_weights.values())
        numerator = 0.0
        denominator = PRIOR_WEIGHT
        for family, weight in family_weights.items():
            capped = min(weight, SOURCE_WEIGHT_CAP * max(total, 1e-9))
            numerator += capped * family_values[family]
            denominator += capped
        score = (PRIOR_WEIGHT * PRIOR_SCORE + numerator) / denominator
        confidence = (denominator - PRIOR_WEIGHT) / denominator
        status = "established" if len(family_weights) >= 2 and confidence >= ESTABLISHED_CONFIDENCE else "provisional"
        scores[model_id] = Score(model_id, kind, score, confidence, len(family_weights), scoring_version, status)
        store.execute(
            "INSERT OR REPLACE INTO scores (model_id, kind, score, confidence, source_count, scoring_version,"
            " computed_at) VALUES (?,?,?,?,?,?,?)",
            (model_id, kind, score, confidence, len(family_weights), scoring_version, utc_now_iso()),
        )
    return scores


@dataclass
class Candidate:
    """A route with its ranking inputs and the reasons for its position."""

    route: dict[str, Any]
    score: float
    confidence: float
    expected_latency_s: float
    utility: float
    tier: str  # free or paid
    reasons: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "route_id": self.route.get("id"),
            "provider": self.route.get("provider_id") or self.route.get("provider"),
            "native_id": self.route.get("native_id"),
            "family": self.route.get("family"),
            "score": round(self.score, 3),
            "confidence": round(self.confidence, 3),
            "expected_latency_s": round(self.expected_latency_s, 1),
            "utility": round(self.utility, 3),
            "tier": self.tier,
            "free": is_free_route(self.route),
            "reasons": list(self.reasons),
        }


def family_of_route(route: dict[str, Any]) -> str:
    family = route.get("family") or ""
    if family:
        return family
    # Extract family from native_id by stripping known prefixes
    native = str(route.get("native_id") or "")
    family = native.split(":")[0] if ":" in native else native
    for prefix in _PROVIDER_PREFIXES:
        family = family.removeprefix(prefix)
    return family


def strength_rank(kind: str, route: dict[str, Any]) -> int:
    """Position of a route's family in the strength order for a kind."""
    order = STRENGTH_ORDER.get(kind, ())
    family = family_of_route(route).lower()
    native = str(route.get("native_id") or "").lower()
    for index, pattern in enumerate(order):
        if pattern in family or pattern in native:
            return index
    return len(order)


def expected_latency_s(kind: str, route: dict[str, Any], probe_latency_ms: int | None = None) -> float:
    """Expected latency: a measured probe latency when present, else the prior.

    Slow four-to-five minute steps are a health signal, not a success score, so
    latency only ever breaks a tie.
    """
    if probe_latency_ms:
        return probe_latency_ms / 1000.0
    family = family_of_route(route).lower()
    for pattern, prior in LATENCY_PRIOR_S.items():
        if pattern in family:
            return prior
    return 180.0


# Where a free model that has passed a tool-call probe ranks when its family
# is not in the strength order (a new release or a stealth model): right after
# the strongest known families, instead of below every known one.
PROVEN_NEW_FAMILY_RANK = 3


def utility_for(
    kind: str,
    route: dict[str, Any],
    score: float,
    confidence: float,
    *,
    small_fix: bool = False,
    rank: int | None = None,
) -> float:
    """Versioned deterministic utility: capability, confidence, strength order.

    A small fix favors a fast adequate model; it never promotes a weak route
    above a strong one for a large task (the small-fix gate lives in policy).
    """
    if rank is None:
        rank = strength_rank(kind, route)
    order_length = max(1, len(STRENGTH_ORDER.get(kind, ())) + 1)
    strength = 1.0 - (rank / order_length)
    utility = 0.55 * score + 0.25 * (100.0 * confidence) + 20.0 * strength
    if small_fix:
        family = family_of_route(route).lower()
        if "north-mini" in family or "mini" in family:
            utility += 15.0
    return utility


def rank_candidates(
    routes: Sequence[dict[str, Any]],
    scores: dict[str, Score],
    *,
    kind: str,
    small_fix: bool = False,
    probe_latencies: dict[str, int] | None = None,
    paid_allowed: bool = False,
    scoring_version: int = SCORING_VERSION,
    proven: frozenset[str] | set[str] = frozenset(),
    track: dict[str, TrackRecord] | None = None,
    loops: dict[str, LoopRecord] | None = None,
    local_last: bool = True,
    needs_vision: bool = False,
) -> list[Candidate]:
    """Rank routes for a kind. Free routes always rank above paid routes.

    ``proven`` holds the route IDs whose latest tool-call probe passed: they
    rank above routes never shown to work with tools, and a proven model from
    a family the strength order does not know yet ranks with the strong ones.

    Ties prefer the lower expected latency, then the newest snapshot at the same
    price, then the stable route ID.

    When ``local_last`` is True (default, controlled by CURATOR_LOCAL_LAST=1),
    local GPU routes are ranked after all remote free routes, so they are only
    tried when every remote free route is truly exhausted (quota, outage).
    Quick vision questions (``needs_vision=True``) are the exception: local
    vision routes rank normally. So is a local model that our own jobs show to
    be faster to an approved result: it goes before every online one it beats.
    """
    latencies = probe_latencies or {}
    track = track or {}
    loops = loops or {}
    reference = track_reference(track)
    pass_rate = review_reference(track)
    candidates: list[Candidate] = []
    proven_of: dict[int, bool] = {}
    for route in routes:
        model_id = str(route.get("model_id") or "")
        score = scores.get(model_id)
        score_value = score.score if score else PRIOR_SCORE
        confidence = score.confidence if score else 0.0
        latency = expected_latency_s(kind, route, latencies.get(str(route.get("id") or "")))
        is_proven = str(route.get("id") or "") in proven
        rank = strength_rank(kind, route)
        if is_proven and rank == len(STRENGTH_ORDER.get(kind, ())):
            rank = min(rank, PROVEN_NEW_FAMILY_RANK)
        utility = utility_for(kind, route, score_value, confidence, small_fix=small_fix, rank=rank)
        record = track.get(track_key(str(route.get("native_id") or "")))
        lrec = loops.get(str(route.get("id") or ""))
        lpts = loop_points(lrec)
        utility += track_points(record, reference) + review_points(record, pass_rate) + lpts
        free = is_free_route(route)
        if not free and not paid_allowed:
            continue
        reasons = [
            f"score {score_value:.1f} (confidence {confidence:.2f})" if score else "no evidence for kind",
            f"strength rank {rank} of {len(STRENGTH_ORDER.get(kind, ()))}",
            "tool calls proven" if is_proven else "tool calls not yet probed",
            f"expected latency {latency:.0f}s",
            "free tier" if free else "paid tier",
        ]
        if score is not None:
            reasons.append(f"score status {score.status}")
        if record is not None:
            reasons.append(
                f"our jobs: {record.finished} of {record.jobs} finished, about"
                f" {record.expected_minutes(reference):.0f} min per finished job"
                f" (typical {reference:.0f}), {track_points(record, reference):+.1f} points"
            )
            if record.judged:
                reasons.append(
                    f"our reviews: {record.passed} of {record.judged} passed"
                    f" (average {pass_rate:.0%}), {review_points(record, pass_rate):+.1f} points"
                )
        if lrec is not None and lrec.loops > 0 and isinstance(lrec.rate, float):
            reasons.append(
                f"loops: {lrec.loops} of {lrec.tries} tries"
                f" ({lrec.rate:.0%}), {lpts:+.1f} points"
            )
        candidates.append(
            Candidate(
                route=route,
                score=score_value,
                confidence=confidence,
                expected_latency_s=latency,
                utility=utility,
                tier="free" if free else "paid",
                reasons=reasons,
            )
        )
        proven_of[id(candidates[-1])] = is_proven
    # Determine local-last ordering: local routes go after remote free routes
    # unless local_last is False or (needs_vision and route has vision).
    def _local_sort_key(candidate: Candidate) -> int:
        """Return sort key for local-last ordering within free tier.

        Returns:
            0 for remote free routes (or local vision exception)
            1 for local free routes (when local_last=True)
            2 for paid routes (handled by tier sort above)
        """
        if candidate.tier != "free":
            return 2
        route = candidate.route
        is_local = str(route.get("privacy_class") or "") == "local"
        if not local_last:
            return 0  # No local-last reordering
        if not is_local:
            return 0  # Remote free routes first
        # Local free route: check vision exception
        if needs_vision and route.get("vision"):
            return 0  # Local vision exception ranks normally
        return 1  # Local non-vision routes last

    candidates.sort(
        key=lambda candidate: (
            0 if candidate.tier == "free" else 1,
            _local_sort_key(candidate),
            0 if proven_of[id(candidate)] else 1,
            -candidate.utility,
            candidate.expected_latency_s,
            _snapshot_epoch(candidate.route),
            str(candidate.route.get("id") or ""),
        )
    )
    return _faster_local_first(candidates, track) if local_last else candidates


def _faster_local_first(candidates: list[Candidate], track: dict[str, TrackRecord]) -> list[Candidate]:
    """A local model goes before the first online one it beats, judged by our own finished jobs."""
    def is_local(candidate: Candidate) -> bool:
        return candidate.tier == "free" and str(candidate.route.get("privacy_class") or "") == "local"

    ordered = list(candidates)
    for local in [c for c in candidates if is_local(c)]:
        name, here = str(local.route.get("native_id") or ""), ordered.index(local)
        place = next((i for i, other in enumerate(ordered[:here]) if other.tier == "free" and not is_local(other)
                      and local_is_faster(track, name, str(other.route.get("native_id") or ""))), None)
        if place is not None:
            ordered.insert(place, ordered.pop(here))
            local.reasons.append("faster here than the online models after it")
    return ordered


def _snapshot_epoch(route: dict[str, Any]) -> float:
    observed = route.get("price_observed_at")
    if not observed:
        return 0.0
    parsed = _parse_date(str(observed))
    return parsed.timestamp() if parsed else 0.0


def catalog_family_index(store: Store) -> dict[str, str]:
    """Map route family to model ID, so priors attach to discovered models."""
    index: dict[str, str] = {}
    for row in store.fetchall("SELECT m.id AS model_id, m.family, r.native_id FROM models m LEFT JOIN routes r ON r.model_id=m.id"):
        family = row.get("family")
        if not family:
            # Use the centralized family extraction function
            family = family_of_route({"native_id": row.get("native_id"), "family": row.get("family")})
        if family:
            index.setdefault(family, row["model_id"])
    return index


def math_round(value: float, digits: int = 3) -> float:
    """Explicit rounding helper (kept for report parity)."""
    factor = 10 ** digits
    return math.floor(value * factor + 0.5) / factor
