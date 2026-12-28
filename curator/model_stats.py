"""Model ratings from finished live jobs.

For each model over a period (7 days, 30 days, all): output tokens per
second, median time to finish a job, finished jobs, share of work accepted
without fixes (accuracy), share finished with all checks passing
(completeness), and -- for reviewers -- the findings that were confirmed.

A job that several models worked on counts for each by its share of the kept
work (output tokens), not in full. Interrupted attempts and provider limits
never count against a model: only finished attempts (``error_class='ok'``
with an ``ended_at``) contribute.

The attempt counting -- the time window, provider fall-throughs, interrupted
attempts, and the per-model track key -- is reused from
:mod:`curator.scoring` (``job_track_record``) instead of being copied a second
time. The share-weighted and per-job metrics below build on top of it.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from statistics import median
from typing import Any

from .scoring import (
    LOOP_MIN_TRIES,
    REVIEW_FAILED,
    REVIEW_PASSED,
    job_track_record,
    loop_record,
    no_work_record,
    track_key,
)
from .store import iso_to_epoch

UNKNOWN = "unknown"

#: A model with fewer finished jobs than this is listed in the ratings but
#: cannot win any category.
MIN_JOBS_TO_WIN = 3

#: All-round score weights (sum to 100). How the all-round score is made:
#: half accuracy (finished work accepted without fixes), thirty percent speed
#: (faster than, or equal to, the typical finish time), twenty percent review
#: (share of the model's issue findings that were confirmed). Each component
#: is 0-100; a model whose any component is unknown cannot win all round.
ALL_ROUND_WEIGHTS = {"accuracy": 50.0, "speed": 30.0, "review": 20.0}

#: A window large enough to mean "all time" for job_track_record.
ALL_DAYS = 100 * 365


@dataclass
class ModelStats:
    """One model's ratings over a period."""

    model: str
    tokens_per_second: float | str
    median_time_to_finish_s: float | str
    finished_jobs: float
    jobs: int
    accuracy: float | str
    completeness: float | str
    findings_confirmed: int
    jobs_worked: int = 0
    all_round_score: float | str = UNKNOWN
    #: Real tries of the last days that can be judged either way, and how many
    #: ended without any change in the worktree. 0 tries stays ``unknown``:
    #: never shown as "0 of 0", which would read as a clean record.
    no_work_tries: int = 0
    no_work_count: int = 0
    #: Determinate ok-vs-looping tries over the period, and how many ended in a
    #: tool-call loop. Fewer than LOOP_MIN_TRIES stays ``unknown``.
    loop_tries: int = 0
    loop_count: int = 0

    @property
    def no_work_display(self) -> str:
        """``7 of 9 tries`` handed in no work, or ``unknown`` with too few tries."""
        if self.no_work_tries <= 0:
            return UNKNOWN
        return f"{self.no_work_count} of {self.no_work_tries} tries"

    @property
    def loop_rate(self) -> float | str:
        """Share of determinate tries that ended looping, or ``unknown``."""
        if self.loop_tries < LOOP_MIN_TRIES:
            return UNKNOWN
        return round(self.loop_count / self.loop_tries, 4)

    @property
    def loops_display(self) -> str:
        """``7 of 9 tries`` ended looping, or ``unknown`` with too few tries."""
        if self.loop_tries < LOOP_MIN_TRIES:
            return UNKNOWN
        return f"{self.loop_count} of {self.loop_tries} tries"

    def as_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "tokens_per_second": self.tokens_per_second,
            "median_time_to_finish_s": self.median_time_to_finish_s,
            "finished_jobs": round(self.finished_jobs, 4),
            "jobs": self.jobs,
            "jobs_worked": self.jobs_worked,
            "accuracy": self.accuracy,
            "completeness": self.completeness,
            "findings_confirmed": self.findings_confirmed,
            "all_round_score": self.all_round_score,
            "no_work": self.no_work_display,
            "no_work_tries": self.no_work_tries,
            "no_work_count": self.no_work_count,
            "loops": self.loops_display,
            "loop_rate": self.loop_rate,
            "loop_tries": self.loop_tries if self.loop_tries >= LOOP_MIN_TRIES else 0,
            "loop_count": self.loop_count if self.loop_tries >= LOOP_MIN_TRIES else 0,
        }


def period_days(period: str) -> int | None:
    """Days for a rating period: ``7``, ``30``, or ``None`` for all time."""
    p = str(period or "all").strip().lower()
    if p in ("7", "7d", "seven", "week"):
        return 7
    if p in ("30", "30d", "thirty", "month"):
        return 30
    if p in ("all", "none", ""):
        return None
    raise ValueError(f"unknown period: {period!r} (use 7, 30, or all)")


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, tz=UTC).isoformat()


def _elapsed(started: str | None, ended: str | None) -> float | None:
    """Seconds between two persisted timestamps, or None if not parseable."""
    if not started or not ended:
        return None
    started_at = iso_to_epoch(started)
    ended_at = iso_to_epoch(ended)
    if started_at is None or ended_at is None:
        return None
    return max(0.0, ended_at - started_at)


def _route_keys(store: Any) -> dict[str, str]:
    """route_id -> track_key (model name) for every route: one query."""
    return {
        str(row["id"]): track_key(str(row["native_id"] or ""))
        for row in store.fetchall("SELECT id, native_id FROM routes")
    }


def model_stats(
    store: Any,
    *,
    period: str = "all",
    now_epoch: float | None = None,
) -> dict[str, ModelStats]:
    """Per-model ratings over a period.

    Reuses :func:`curator.scoring.job_track_record` for the attempt counting
    (window, provider fall-throughs, interrupted attempts, track key). Adds
    tokens per second, median finish time, share-weighted finished jobs,
    accuracy, completeness, and confirmed reviewer findings.
    """
    import time

    now = now_epoch if now_epoch is not None else time.time()
    days = period_days(period)
    window_days = ALL_DAYS if days is None else days
    since = _iso(now - window_days * 86400)

    # Reused counting from scoring: window, fall-throughs, interrupted attempts,
    # track key, review attribution.
    base = job_track_record(store, window_days=window_days, now_epoch=now)

    route_keys = _route_keys(store)

    # No-work tries per route and kind over the last days (scoring's tally),
    # aggregated per model across kinds for the ratings display. A record with
    # too few tries is "unknown": it contributes nothing rather than a made-up
    # count, so the model line never reads "1 of 1 tries" as a verdict.
    nowork = no_work_record(store, now_epoch=now, window_days=min(window_days, 7))
    model_no_work_tries: dict[str, int] = {}
    model_no_work_count: dict[str, int] = {}
    for (route_id, _kind), record in nowork.items():
        if record.rate == UNKNOWN:
            continue
        key = route_keys.get(str(route_id))
        if not key:
            continue
        model_no_work_tries[key] = model_no_work_tries.get(key, 0) + record.tries
        model_no_work_count[key] = model_no_work_count.get(key, 0) + record.no_work

    # Loop tries per route over the requested period, aggregated across routes
    # sharing the same model track key. Fewer than LOOP_MIN_TRIES stays unknown.
    loop_records = loop_record(store, now_epoch=now, window_days=window_days)
    model_loop_tries: dict[str, int] = {}
    model_loop_count: dict[str, int] = {}
    for route_id, record in loop_records.items():
        key = route_keys.get(str(route_id))
        if not key:
            continue
        model_loop_tries[key] = model_loop_tries.get(key, 0) + record.tries
        model_loop_count[key] = model_loop_count.get(key, 0) + record.loops

    # Finished attempts within the window, with output tokens: one query, not
    # one per model. error_class='ok' already excludes provider limits; ended_at
    # excludes interrupted (still running) attempts.
    attempts = store.fetchall(
        "SELECT a.job_id, a.route_id, a.tokens_out, a.started_at, a.ended_at"
        " FROM attempts a"
        " WHERE a.ended_at IS NOT NULL AND a.started_at >= ? AND a.error_class = 'ok'",
        (since,),
    )

    model_tokens: dict[str, float] = {}
    model_seconds: dict[str, float] = {}
    model_elapsed: dict[str, list[float]] = {}
    # Per job: model -> output tokens, used to weight each model's share of the
    # kept work.
    job_model_tokens: dict[str, dict[str, float]] = {}
    for row in attempts:
        key = route_keys.get(str(row["route_id"]))
        if not key:
            continue
        elapsed = _elapsed(row["started_at"], row["ended_at"])
        tokens = float(row["tokens_out"] or 0.0)
        model_tokens[key] = model_tokens.get(key, 0.0) + tokens
        if elapsed is not None:
            model_seconds[key] = model_seconds.get(key, 0.0) + elapsed
            model_elapsed.setdefault(key, []).append(elapsed)
        per_job = job_model_tokens.setdefault(str(row["job_id"]), {})
        per_job[key] = per_job.get(key, 0.0) + tokens

    # Share of the kept work per model per job (output tokens; equal split when
    # no token data). These shares sum to one per job. Computed once and reused
    # for finished jobs, accuracy, and completeness.
    job_shares: dict[str, dict[str, float]] = {}
    model_finished_jobs: dict[str, float] = {}
    model_jobs_worked: dict[str, int] = {}
    for job_id, by_model in job_model_tokens.items():
        total = sum(by_model.values())
        if total > 0:
            shares = {m: t / total for m, t in by_model.items()}
        else:
            share = 1.0 / len(by_model)
            shares = {m: share for m in by_model}
        job_shares[job_id] = shares
        for model, share in shares.items():
            model_finished_jobs[model] = model_finished_jobs.get(model, 0.0) + share
            model_jobs_worked[model] = model_jobs_worked.get(model, 0) + 1

    stats: dict[str, ModelStats] = {}
    for model in set(base) | set(model_tokens):
        record = base.get(model)
        stats[model] = ModelStats(
            model=model,
            tokens_per_second=UNKNOWN,
            median_time_to_finish_s=UNKNOWN,
            finished_jobs=model_finished_jobs.get(model, 0.0),
            jobs=record.jobs if record else 0,
            jobs_worked=model_jobs_worked.get(model, 0),
            accuracy=UNKNOWN,
            completeness=UNKNOWN,
            findings_confirmed=0,
            no_work_tries=model_no_work_tries.get(model, 0),
            no_work_count=model_no_work_count.get(model, 0),
            loop_tries=model_loop_tries.get(model, 0) if model_loop_tries.get(model, 0) >= LOOP_MIN_TRIES else 0,
            loop_count=model_loop_count.get(model, 0) if model_loop_tries.get(model, 0) >= LOOP_MIN_TRIES else 0,
        )
        if model_seconds.get(model, 0.0) > 0 and model_tokens.get(model, 0.0) > 0:
            stats[model].tokens_per_second = round(model_tokens[model] / model_seconds[model], 4)
        if model_elapsed.get(model):
            stats[model].median_time_to_finish_s = round(median(model_elapsed[model]), 4)

    # Reviews within the window: one query, not one per model.
    reviews = store.fetchall(
        "SELECT r.job_id, r.round, r.decision, r.created_at, r.reviewer_route_id"
        " FROM reviews r WHERE r.created_at >= ?",
        (since,),
    )
    job_reviews: dict[str, list[dict[str, Any]]] = {}
    for row in reviews:
        job_reviews.setdefault(str(row["job_id"]), []).append(dict(row))

    def job_latest_decision(job_id: str) -> str | None:
        revs = job_reviews.get(job_id) or []
        if not revs:
            return None
        latest = max(revs, key=lambda r: str(r["created_at"] or ""))
        return latest["decision"]

    def job_has_issues(job_id: str) -> bool:
        return any(r["decision"] == REVIEW_FAILED for r in (job_reviews.get(job_id) or []))

    model_accuracy_num: dict[str, float] = {}
    model_accuracy_den: dict[str, float] = {}
    model_completeness_num: dict[str, float] = {}
    model_completeness_den: dict[str, float] = {}
    reviewer_issues: dict[str, int] = {}
    reviewer_confirmed: dict[str, int] = {}
    # Count issue findings per (reviewer, job) so a reviewer who re-posts the
    # same finding in a later round is counted once for that job.
    reviewer_issue_jobs: dict[str, set[str]] = {}

    for job_id, shares in job_shares.items():
        decision = job_latest_decision(job_id)
        reviewed = decision is not None
        accepted_without_fixes = (
            reviewed and decision == REVIEW_PASSED and not job_has_issues(job_id)
        )
        all_checks_passed = decision == REVIEW_PASSED
        if not reviewed:
            # Unreviewed finished work: we cannot tell whether checks passed.
            continue
        for model, share in shares.items():
            model_accuracy_den[model] = model_accuracy_den.get(model, 0.0) + share
            model_completeness_den[model] = model_completeness_den.get(model, 0.0) + share
            if accepted_without_fixes:
                model_accuracy_num[model] = model_accuracy_num.get(model, 0.0) + share
            if all_checks_passed:
                model_completeness_num[model] = model_completeness_num.get(model, 0.0) + share

    for row in reviews:
        if row["decision"] != REVIEW_FAILED:
            continue
        reviewer = route_keys.get(str(row["reviewer_route_id"] or ""))
        if reviewer is None:
            continue
        reviewer_issue_jobs.setdefault(reviewer, set()).add(str(row["job_id"]))

    for reviewer, job_ids in reviewer_issue_jobs.items():
        reviewer_issues[reviewer] = len(job_ids)
        reviewer_confirmed[reviewer] = sum(
            1 for job_id in job_ids if job_latest_decision(job_id) == REVIEW_FAILED
        )

    for model, st in stats.items():
        den = model_accuracy_den.get(model, 0.0)
        if den > 0:
            st.accuracy = round(model_accuracy_num.get(model, 0.0) / den, 4)
        den = model_completeness_den.get(model, 0.0)
        if den > 0:
            st.completeness = round(model_completeness_num.get(model, 0.0) / den, 4)
        st.findings_confirmed = reviewer_confirmed.get(model, 0)

    # All-round score: 0.5*accuracy + 0.3*speed + 0.2*review, each 0-100.
    reference_s = _reference_seconds(base)
    for model, st in stats.items():
        acc = st.accuracy
        med = st.median_time_to_finish_s
        total_issues = reviewer_issues.get(model, 0)
        confirmed = st.findings_confirmed
        review = UNKNOWN if total_issues == 0 else round(confirmed / total_issues * 100, 4)
        if acc != UNKNOWN and med != UNKNOWN and review != UNKNOWN:
            acc_score = acc * 100.0
            speed = 100.0 if med <= reference_s else max(0.0, 100.0 * reference_s / med)
            score = (
                ALL_ROUND_WEIGHTS["accuracy"] * acc_score
                + ALL_ROUND_WEIGHTS["speed"] * speed
                + ALL_ROUND_WEIGHTS["review"] * review
            ) / 100.0
            st.all_round_score = round(score, 4)

    return stats


def _reference_seconds(base: dict[str, Any]) -> float:
    """Typical finish time in seconds: median minutes per finished job."""
    from .scoring import track_reference

    return track_reference(base) * 60.0


def _known(value: float | str) -> bool:
    return value != UNKNOWN


def _winner_entry(model: str | None, stats: dict[str, ModelStats], metric: str) -> dict[str, Any] | None:
    if model is None:
        return None
    st = stats[model]
    return {
        "model": model,
        "jobs": st.jobs_worked,
        metric: getattr(st, metric),
    }


def winners(
    stats: dict[str, ModelStats],
    *,
    min_jobs: int = MIN_JOBS_TO_WIN,
) -> dict[str, dict[str, Any] | None]:
    """Best writer, reviewer, fastest, and all-round model.

    A model with fewer than ``min_jobs`` finished jobs is listed in the
    ratings but cannot win. Ties are broken by more finished jobs, then the
    model name, so the result is deterministic.
    """
    eligible = {
        model: st for model, st in stats.items() if st.jobs_worked >= min_jobs
    }

    def accuracy_key(st: ModelStats) -> float | None:
        return st.accuracy if _known(st.accuracy) else None

    def review_count_key(st: ModelStats) -> float | None:
        return float(st.findings_confirmed) if st.findings_confirmed > 0 else None

    def speed_key(st: ModelStats) -> float | None:
        if not _known(st.median_time_to_finish_s):
            return None
        return -st.median_time_to_finish_s

    def all_round_key(st: ModelStats) -> float | None:
        return st.all_round_score if _known(st.all_round_score) else None

    def pick(key) -> str | None:
        best: tuple[str, float, int] | None = None
        for model in sorted(eligible):
            st = eligible[model]
            value = key(st)
            if value is None:
                continue
            if best is None:
                best = (model, value, st.jobs_worked)
                continue
            _, best_value, best_jobs = best
            if value > best_value or (value == best_value and st.jobs_worked > best_jobs):
                best = (model, value, st.jobs_worked)
        return best[0] if best is not None else None

    return {
        "writer": _winner_entry(pick(accuracy_key), stats, "accuracy"),
        "reviewer": _winner_entry(pick(review_count_key), stats, "findings_confirmed"),
        "fastest": _winner_entry(pick(speed_key), stats, "median_time_to_finish_s"),
        "allround": _winner_entry(pick(all_round_key), stats, "all_round_score"),
    }
