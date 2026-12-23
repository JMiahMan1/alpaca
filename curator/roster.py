"""Model roster: orchestrator knows its own model card and the models it has.

One card per usable model from real columns (check with PRAGMA table_info):
context, tool use, vision, speed, free or paid, privacy, open or cooling down now,
and measured results per kind of work: jobs tried, finished, sent back by review,
stalled, typical time. Every value says where it comes from (measured, provider,
guessed from the name) and how many samples. Unknown stays unknown.

A rating per skill (coding, review, planning, long context, vision). Few samples
pull towards the family's normal rating; more samples count more. Explain each
rating in one plain sentence.

Use it: the reviewer pick prefers models rated higher for review than the job's
author, and never the author itself. When none is open, wait as today, do not
accept a weaker one silently. Show old and new choice for 20 real-looking cases
in a test table.

GET /api/roster (normal token check) and a short text form that fits 8k context,
for an orchestrator model to read: who am I, what can I use now, what is each
good at, when will the others be free.

Speed: one card list under 200 ms with 1,200 routes and 50,000 attempts; put
the measurement in the report.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from .scoring import (
    STRENGTH_ORDER,
    family_of_route,
    job_track_record,
    strength_rank,
    track_key,
    track_points,
    track_reference,
)
from .store import Store, utc_now_iso

log = logging.getLogger("curator.roster")

# Skill categories for rating (matching brief: coding, review, planning, long_context, vision)
SKILLS = (
    "coding",
    "review",
    "planning",
    "long_context",
    "vision",
)

# Map from brief's "kind" to primary skill for rating
KIND_TO_SKILL = {
    "backend_agentic": "coding",
    "frontend_ui": "coding",
    "tests_ci": "coding",
    "reasoning_planning": "planning",
    "long_context": "long_context",
    "vision_research": "vision",
    "writing": "coding",
    "ui": "ui",
}

# Default prior when no family strength is known (0-100 scale)
DEFAULT_PRIOR: dict[str, float] = {"coding": 50, "review": 50, "planning": 50, "long_context": 50, "vision": 30}

# Prior weight for Bayesian shrinkage (equivalent to 5 samples)
PRIOR_WEIGHT = 5

# Family prior bounds (0-100 scale)
FAMILY_PRIOR_MIN = 30
FAMILY_PRIOR_MAX = 70

# Exploration: fraction of reviews that go to most promising unproven free model
EXPLORATION_FRACTION = 0.1  # 1 in 10

# Error classes that reflect the model's own work (not provider issues)
MODEL_ERROR_CLASSES = frozenset({
    "ok",
    "verification_failed",
    "unknown",
    "stalled",
    "looping",
    "timeout",
    "caller_error",
    "invalid_brief",
})

# Error classes that are provider issues (don't reflect on model capability)
PROVIDER_ERROR_CLASSES = frozenset({
    "quota_exhausted",
    "paid_only",
    "cancelled",
    "capacity_limited",
    "rate_limited",
    "unavailable",
    "credit_error",
    "auth_error",
    "transport_error",
    "transport_error_exhausted",
})

# Review decisions that count as "sent back" (model needs to fix work)
REVIEW_SENT_BACK_DECISIONS = frozenset({
    "rejected",
    "accepted_with_fixes",
    "ai_issues_found",
    "sent_back",  # legacy, kept for compatibility
})

# Review decisions that count as "accepted" (work was approved)
REVIEW_ACCEPTED_DECISIONS = frozenset({
    "accepted",
    "ai_reviewed_committed",
    "committed_and_pushed",
    "accepted_with_fixes",  # person accepted with fixes - counts as approval
})


def wilson_lower_bound(successes: int, trials: int, confidence: float = 0.95) -> float:
    """Lower bound of Wilson score interval for a binomial proportion.

    Returns value in 0-100 scale. For 0 trials, returns 0 (no evidence).
    """
    if trials <= 0:
        return 0.0
    # z-score for 95% confidence
    z = 1.96
    phat = successes / trials
    denominator = 1 + z * z / trials
    centre = phat + z * z / (2 * trials)
    adjustment = z * math.sqrt(phat * (1 - phat) / trials + z * z / (4 * trials * trials))
    lower = (centre - adjustment) / denominator
    return max(0.0, min(100.0, lower * 100))


@dataclass
class ModelCard:
    """Complete model card with measured and claimed data from real DB columns."""

    # Identity (from routes table)
    model_id: str
    route_id: str | None = None
    provider_id: str | None = None
    native_id: str | None = None
    family: str | None = None

    # Static claims from routes table columns (PRAGMA table_info(routes))
    context_tokens: int | None = None
    context_provenance: str = "unknown"
    output_tokens: int | None = None
    tool_support: bool = False
    vision: bool = False
    free: bool = True
    stealth: bool = False
    stealth_evidence: str = ""
    price_in_microusd: int | None = None
    price_out_microusd: int | None = None
    price_observed_at: str | None = None
    privacy_class: str = "hosted"
    enabled: bool = True
    deny_reason: str | None = None
    tombstoned: bool = False
    concurrency_group: str | None = None
    quota_group: str | None = None

    # From card_json (provider card)
    modalities: list[str] = field(default_factory=list)
    structured_output: bool = False
    speed_tier: str | None = None
    quota_info: dict[str, Any] = field(default_factory=dict)

    # Measured results per kind (from observations, scores, attempts, reviews)
    # Each kind -> {success_rate, avg_time_s, sample_count, review_findings, rework_rounds, stalled_count, source, samples}
    measured: dict[str, dict[str, Any]] = field(default_factory=dict)

    # Aggregate ratings per skill (0-100)
    # skill -> {score, confidence, source, evidence_sentence, samples, family_prior}
    ratings: dict[str, dict[str, Any]] = field(default_factory=dict)

    # Weak points (from calibration, measured failures)
    weak_points: list[str] = field(default_factory=list)

    # Health / availability (from probes)
    probe_state: dict[str, Any] | None = None
    is_cooling: bool = False
    cooling_until: str | None = None

    # Metadata
    last_updated: str = field(default_factory=lambda: utc_now_iso())
    calibration_score: float | None = None
    calibration_date: str | None = None

    def as_dict(self, include_measured: bool = True) -> dict[str, Any]:
        d = {
            "model_id": self.model_id,
            "route_id": self.route_id,
            "provider_id": self.provider_id,
            "native_id": self.native_id,
            "family": self.family,
            "context_tokens": self.context_tokens,
            "context_provenance": self.context_provenance,
            "output_tokens": self.output_tokens,
            "tool_support": self.tool_support,
            "vision": self.vision,
            "structured_output": self.structured_output,
            "speed_tier": self.speed_tier,
            "privacy_class": self.privacy_class,
            "free": self.free,
            "price_in_microusd": self.price_in_microusd,
            "price_out_microusd": self.price_out_microusd,
            "price_observed_at": self.price_observed_at,
            "enabled": self.enabled,
            "deny_reason": self.deny_reason,
            "tombstoned": self.tombstoned,
            "concurrency_group": self.concurrency_group,
            "quota_group": self.quota_group,
            "modalities": self.modalities,
            "quota_info": self.quota_info,
            "ratings": self.ratings,
            "weak_points": self.weak_points,
            "probe_state": self.probe_state,
            "is_cooling": self.is_cooling,
            "cooling_until": self.cooling_until,
            "last_updated": self.last_updated,
            "calibration_score": self.calibration_score,
            "calibration_date": self.calibration_date,
            "stealth": self.stealth,
            "stealth_evidence": self.stealth_evidence,
        }
        if include_measured:
            d["measured"] = self.measured
        return d

    def get_rating(self, skill: str) -> float | None:
        """Get rating for a skill, or None if unknown."""
        rating = self.ratings.get(skill)
        if rating and isinstance(rating, dict):
            return rating.get("score")
        return None

    def get_rating_detail(self, skill: str) -> dict[str, Any] | None:
        """Get full rating detail for a skill."""
        return self.ratings.get(skill)

    def rating_sentence(self, skill: str) -> str:
        """One plain sentence explaining the rating."""
        detail = self.get_rating_detail(skill)
        if not detail:
            return f"No {skill} rating available."
        score = detail.get("score", 0)
        confidence = detail.get("confidence", 0)
        source = detail.get("source", "unknown")
        samples = detail.get("samples", 0)
        evidence = detail.get("evidence", "")
        if evidence:
            return f"Rated {score:.0f}/100 for {skill} ({confidence:.0%} confidence, {source}, {samples} samples): {evidence}"
        return f"Rated {score:.0f}/100 for {skill} ({confidence:.0%} confidence, {source}, {samples} samples)."

    def is_usable(self) -> bool:
        """Check if model is usable (enabled, not tombstoned, not denied)."""
        return self.enabled and not self.tombstoned and not self.deny_reason

    def is_available_now(self) -> bool:
        """Check if model is available now (healthy probe, not cooling)."""
        if not self.is_usable():
            return False
        if self.is_cooling:
            return False
        if self.probe_state:
            tool_state = self.probe_state.get("tool_state")
            text_state = self.probe_state.get("text_state")
            if tool_state in {"unavailable", "rate_limited", "quota_exhausted", "paid_only", "safety_blocked", "timeout"}:
                return False
            if text_state in {"unavailable", "rate_limited", "quota_exhausted", "paid_only", "safety_blocked", "timeout"}:
                return False
        return True


@dataclass
class OrchestratorCard:
    """The orchestrator's self-knowledge card."""

    model_id: str
    route_id: str | None = None
    context_size: int = 8192
    ratings: dict[str, dict[str, Any]] = field(default_factory=dict)
    weak_points: list[str] = field(default_factory=list)
    available_models: list[dict[str, Any]] = field(default_factory=list)
    last_updated: str = field(default_factory=lambda: utc_now_iso())

    def as_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "route_id": self.route_id,
            "context_size": self.context_size,
            "ratings": self.ratings,
            "weak_points": self.weak_points,
            "available_models": self.available_models,
            "last_updated": self.last_updated,
        }

    def get_rating(self, skill: str) -> float | None:
        rating = self.ratings.get(skill)
        if rating and isinstance(rating, dict):
            return rating.get("score")
        return None


class ModelRoster:
    """Manages model cards, ratings, and orchestrator self-knowledge."""

    def __init__(
        self,
        store: Store,
        curator_api: Any,
        orchestrator_route_id: str | None = None,
    ) -> None:
        self.store = store
        self.curator = curator_api
        self.orchestrator_route_id = orchestrator_route_id
        self._cards: dict[str, ModelCard] = {}  # keyed by route_id
        self._cards_by_model: dict[str, list[str]] = defaultdict(list)  # model_id -> list of route_ids
        self._orchestrator_card: OrchestratorCard | None = None
        self._family_stats: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        self._load_cards()

    def _load_cards(self) -> None:
        """Load model cards from database routes table. One card per route."""
        routes = self.curator.catalog.routes()

        # Collect all route_ids for batch queries
        route_ids = [str(route["id"]) for route in routes]

        # Batch fetch probe states for all routes - single query
        probe_states: dict[str, dict[str, Any]] = {}
        if route_ids:
            placeholders = ",".join(["?"] * len(route_ids))
            probe_rows = self.store.fetchall(
                f"""
                SELECT route_id, tier, state, started_at, reset_at
                FROM probes
                WHERE route_id IN ({placeholders}) AND state != 'probe_failed'
                ORDER BY route_id, tier, started_at DESC
                """,
                tuple(route_ids),
            )
            # Keep only the latest per route_id + tier
            seen: set[tuple[str, str]] = set()
            for row in probe_rows:
                key = (str(row["route_id"]), str(row["tier"]))
                if key not in seen:
                    seen.add(key)
                    route_id = str(row["route_id"])
                    if route_id not in probe_states:
                        probe_states[route_id] = {}
                    probe_states[route_id][row["tier"]] = {
                        "state": row["state"],
                        "started_at": row["started_at"],
                        "reset_at": row["reset_at"],
                    }

        # Batch fetch route_health for all routes - single query
        health_data: dict[str, str | None] = {}
        if route_ids:
            placeholders = ",".join(["?"] * len(route_ids))
            health_rows = self.store.fetchall(
                f"SELECT route_id, cooldown_until FROM route_health WHERE route_id IN ({placeholders})",
                tuple(route_ids),
            )
            for row in health_rows:
                health_data[str(row["route_id"])] = row["cooldown_until"]

        for route in routes:
            route_id = str(route["id"])
            model_id = str(route.get("model_id") or route.get("native_id") or route_id)
            card = self._build_card_from_route(route, probe_states.get(route_id), health_data.get(route_id))
            self._cards[route_id] = card
            self._cards_by_model[model_id].append(route_id)

        # Load measured data from observations, scores, attempts, reviews
        self._load_measured_data()

        # Compute ratings with Bayesian shrinkage
        self._compute_ratings()

        # Build orchestrator card
        self._build_orchestrator_card()

    def _build_card_from_route(
        self,
        route: dict[str, Any],
        probe_state_data: dict[str, Any] | None = None,
        cooldown_until: str | None = None,
    ) -> ModelCard:
        """Build a ModelCard from a route record (real columns only)."""
        model_id = str(route.get("model_id") or route.get("native_id") or route["id"])
        native_id = str(route.get("native_id") or "")
        family = str(route.get("family") or "")
        if not family:
            # Use the centralized family extraction function from scoring.py
            family = family_of_route(route)
        if not family:
            family = native_id  # fallback
        card_json = route.get("card_json")
        card_data = {}
        if card_json:
            with contextlib.suppress(json.JSONDecodeError):
                card_data = json.loads(card_json)

        # Detect stealth model: free route whose description says stealth/cloaked/code name,
        # or whose name matches no known model family. Evidence text stored for API correction.
        route_native_id = str(route.get("native_id") or "")
        route_description = str(route.get("description") or "").lower()
        is_stealth = False
        stealth_evidence = ""
        stealth_keywords = ["stealth", "cloaked", "code name", "pre-release", "anonymous", "not_a_chat_model"]
        for kw in stealth_keywords:
            if kw in route_description:
                is_stealth = True
                stealth_evidence = f"description contains '{kw}'"
                break
        # Also check if free model name matches no known family
        if not is_stealth and route.get("free"):
            # If native_id has a known provider prefix but no family, could be stealth
            known_prefixes = ["opencode/", "openrouter/", "nvidia/", "google/", "orcarouter/", "cohere/", "cline-pass/", "cloudflare-workers-ai/"]
            has_known_prefix = any(route_native_id.startswith(p) for p in known_prefixes)
            if has_known_prefix:
                # Check if family was successfully extracted
                family = str(route.get("family") or "")
                if not family or family == native_id:
                    is_stealth = True
                    stealth_evidence = "free model with no family extraction; possible code name"
        # Also check catalog-provided stealth flag
        if str(route.get("stealth") or "").lower() == "true":
            is_stealth = True
            stealth_evidence = route.get("stealth_evidence", "catalog marked stealth") or "catalog marked stealth"

        card.stealth = is_stealth
        card.stealth_evidence = stealth_evidence

        # Use pre-fetched probe state (batched query)
        probe_state = None
        if probe_state_data:
            probe_state = {
                "text_state": probe_state_data.get("text", {}).get("state"),
                "tool_state": probe_state_data.get("tool_call", {}).get("state"),
                "text_reset_at": probe_state_data.get("text", {}).get("reset_at"),
                "tool_reset_at": probe_state_data.get("tool_call", {}).get("reset_at"),
                "text_at": probe_state_data.get("text", {}).get("started_at"),
                "tool_at": probe_state_data.get("tool_call", {}).get("started_at"),
            }
            # Filter out None values
            probe_state = {k: v for k, v in probe_state.items() if v is not None}

        # Check cooling from pre-fetched route_health - only cooling if cooldown_until > now
        is_cooling = False
        cooling_until = None
        if cooldown_until:
            try:
                cooldown_time = datetime.fromisoformat(cooldown_until.replace("Z", "+00:00"))
                now = datetime.now(UTC)
                if cooldown_time > now:
                    is_cooling = True
                    cooling_until = cooldown_until
            except Exception:
                pass

        return ModelCard(
            model_id=model_id,
            route_id=str(route["id"]),
            provider_id=str(route.get("provider_id") or ""),
            native_id=native_id,
            family=family,
            context_tokens=route.get("context_tokens"),
            context_provenance=str(route.get("context_provenance") or "unknown"),
            output_tokens=route.get("output_tokens"),
            tool_support=bool(route.get("tool_support")),
            vision=bool(route.get("vision")),
            free=bool(route.get("free")),
            price_in_microusd=route.get("price_in_microusd"),
            price_out_microusd=route.get("price_out_microusd"),
            price_observed_at=route.get("price_observed_at"),
            privacy_class=str(route.get("privacy_class") or "hosted"),
            enabled=bool(route.get("enabled", 1)),
            deny_reason=route.get("deny_reason"),
            tombstoned=bool(route.get("tombstoned")),
            concurrency_group=route.get("concurrency_group"),
            quota_group=route.get("quota_group"),
            modalities=json.loads(route.get("modalities_json") or "[]"),
            structured_output=card_data.get("structured_output", False),
            speed_tier=card_data.get("speed_tier"),
            quota_info=card_data.get("quota_info", {}),
            probe_state=probe_state,
            is_cooling=is_cooling,
            cooling_until=cooling_until,
        )

    def _load_measured_data(self) -> None:
        """Load measured outcomes from observations, scores, attempts, reviews."""
        # Load scores (from scoring.py) - apply to all routes of this model
        score_rows = self.store.fetchall(
            "SELECT model_id, kind, score, confidence, source_count, scoring_version, computed_at FROM scores"
        )
        for row in score_rows:
            model_id = str(row["model_id"])
            kind = str(row["kind"])
            for route_id in self._cards_by_model.get(model_id, []):
                card = self._cards.get(route_id)
                if card:
                    card.measured[kind] = {
                        "score": row["score"],
                        "confidence": row["confidence"],
                        "source_count": row["source_count"],
                        "scoring_version": row["scoring_version"],
                        "computed_at": row["computed_at"],
                        "source": "scoring",
                        "samples": row["source_count"],
                    }

        # Load observations - apply to all routes of this model
        obs_rows = self.store.fetchall(
            "SELECT model_id, kind, source_type, source_id, raw_value, normalized_score, sample_size, grader_version, metadata_json, created_at FROM observations"
        )
        for row in obs_rows:
            model_id = str(row["model_id"])
            kind = str(row["kind"])
            for route_id in self._cards_by_model.get(model_id, []):
                card = self._cards.get(route_id)
                if not card:
                    continue
                if kind not in card.measured:
                    card.measured[kind] = {}
                existing = card.measured[kind]
                # Merge, preferring scoring data if present
                if "source" not in existing or existing["source"] != "scoring":
                    card.measured[kind].update({
                        "source_type": row["source_type"],
                        "source_id": row["source_id"],
                        "raw_value": row["raw_value"],
                        "normalized_score": row["normalized_score"],
                        "sample_size": row["sample_size"],
                        "grader_version": row["grader_version"],
                        "metadata": json.loads(row["metadata_json"] or "{}"),
                        "observed_at": row["created_at"],
                        "source": "observation",
                        "samples": row["sample_size"],
                    })

        # Load job outcomes (attempts, reviews) - single query per table
        self._load_job_outcomes()

        # Load track record from our own jobs (scoring.py job_track_record)
        self._load_track_record()

    def _load_job_outcomes(self) -> None:
        """Load measured job outcomes per model per kind.

        Count only attempts that say something about the model's work.
        Provider issues (quota, paid, cancelled, capacity) are not the model's fault.
        Review verdict belongs to the model that did the work (HEARTBEAT/DONE events).
        """
        # Get attempts with their route and job outcome - single query
        rows = self.store.fetchall(
            """
            SELECT a.route_id, a.job_id, a.attempt_number, a.error_class, a.result_class,
                   a.tokens_in, a.tokens_out, a.started_at, a.ended_at, j.kind, j.state as job_state,
                   r.native_id, r.model_id
            FROM attempts a
            JOIN jobs j ON j.id = a.job_id
            LEFT JOIN routes r ON r.id = a.route_id
            WHERE a.ended_at IS NOT NULL
            ORDER BY a.started_at DESC
            LIMIT 50000
            """
        )

        # Get reviews - single query (no join on attempt_number=round; verdict belongs to
        # the model that did the work per HEARTBEAT/DONE events)
        review_rows = self.store.fetchall(
            """
            SELECT job_id, round, decision, reviewer_route_id, created_at
            FROM reviews
            WHERE decision IS NOT NULL
            """
        )

        # Get models that worked on each job from HEARTBEAT and DONE events
        work_models = self.store.fetchall(
            """
            SELECT DISTINCT job_id, json_extract(payload_json, '$.native_id') AS native_id
            FROM job_events
            WHERE type IN ('HEARTBEAT', 'DONE') AND json_extract(payload_json, '$.native_id') IS NOT NULL
            """
        )
        job_work_models: dict[str, list[str]] = defaultdict(list)
        for row in work_models:
            job_work_models[str(row["job_id"])].append(str(row["native_id"]))

        # Build review lookup by job_id -> list of (decision, worker_native_id)
        review_by_job: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for rr in review_rows:
            review_by_job[str(rr["job_id"])].append(dict(rr))

        # Aggregate per route per kind (one card per route)
        stats: dict[str, dict[str, dict[str, Any]]] = defaultdict(lambda: defaultdict(lambda: {
            "attempts": 0,
            "finished": 0,
            "failed": 0,
            "stalled": 0,
            "provider_failure": 0,
            "review_sent_back": 0,
            "review_accepted": 0,
            "rework_rounds": 0,
            "total_time_s": 0.0,
            "samples": 0,
        }))

        for row in rows:
            route_id = str(row["route_id"] or "")
            if not route_id or route_id not in self._cards:
                continue
            kind = str(row["kind"] or "unknown")
            stat = stats[route_id][kind]

            error_class = str(row["error_class"] or "")
            # Only count attempts that reflect on the model's capability
            if error_class in MODEL_ERROR_CLASSES:
                stat["attempts"] += 1
                stat["samples"] += 1
                if error_class == "ok":
                    stat["finished"] += 1
                elif error_class in ("stalled", "looping", "timeout"):
                    stat["stalled"] += 1
                else:
                    stat["failed"] += 1
            elif error_class in PROVIDER_ERROR_CLASSES:
                # Provider issue - track separately but don't count against model
                stat["provider_failure"] += 1
            else:
                # Unknown error class - do not count against model capability.
                # Provider limits, lost connections, cancelled jobs, Curator restarts,
                # and very short attempts are not the model's fault.
                pass

            # Time (for finished attempts only)
            if error_class == "ok":
                try:
                    start = datetime.fromisoformat(str(row["started_at"]).replace("Z", "+00:00"))
                    end = datetime.fromisoformat(str(row["ended_at"]).replace("Z", "+00:00"))
                    stat["total_time_s"] += (end - start).total_seconds()
                except Exception:
                    pass

        # Reviews - verdict belongs to the model that did the work, once per review
        # attributed to the model that wrote the last commits before that review
        reviewed_jobs: set[str] = set()
        for job_id, reviews in review_by_job.items():
            if job_id in reviewed_jobs:
                continue
            reviewed_jobs.add(job_id)

            # Get attempts for this job, ordered by ended_at (most recent first)
            job_attempts = [r for r in rows if str(r["job_id"]) == job_id]
            job_attempts.sort(key=lambda r: str(r.get("ended_at") or ""), reverse=True)

            # Get work models for this job from HEARTBEAT/DONE events
            job_work_native_ids = job_work_models.get(job_id, [])

            # For each review, find the model that wrote the last commits before that review
            for rev in reviews:
                decision = str(rev.get("decision") or "")
                review_created_at = rev.get("created_at")

                # Find the model that wrote the last commits before this review
                # by looking at the most recent attempt that ended before the review
                attributed_model_native_id = None
                for attempt in job_attempts:
                    attempt_ended_at = attempt.get("ended_at")
                    if attempt_ended_at and review_created_at:
                        try:
                            from datetime import datetime as dt
                            ended = dt.fromisoformat(str(attempt_ended_at).replace("Z", "+00:00"))
                            created = dt.fromisoformat(str(review_created_at).replace("Z", "+00:00"))
                            if ended < created:
                                attributed_model_native_id = str(attempt.get("native_id") or "")
                                break
                        except Exception:
                            if not attributed_model_native_id:
                                attributed_model_native_id = str(attempt.get("native_id") or "")
                                break

                # Attribute the verdict to the model that wrote the last commits
                # Find the card for each route that worked on this job
                for route_id, card in self._cards.items():
                    if attributed_model_native_id and card.native_id == attributed_model_native_id:
                        stat = stats[route_id]["review"] if "review" in stats[route_id] else stats[route_id].setdefault("review", {
                            "attempts": 0, "finished": 0, "failed": 0, "stalled": 0,
                            "provider_failure": 0, "review_sent_back": 0, "review_accepted": 0,
                            "rework_rounds": 0, "total_time_s": 0.0, "samples": 0,
                        })
                        if decision in REVIEW_SENT_BACK_DECISIONS:
                            stat["review_sent_back"] += 1
                        elif decision in REVIEW_ACCEPTED_DECISIONS:
                            stat["review_accepted"] += 1
                        if rev.get("round", 0) > 1:
                            stat["rework_rounds"] += rev.get("round", 1) - 1
                        break  # only count each review once

        # Write measured data to cards
        for route_id, kinds in stats.items():
            card = self._cards.get(route_id)
            if not card:
                continue
            for kind, stat in kinds.items():
                total_attempts = stat["attempts"] + stat["provider_failure"]
                if total_attempts == 0:
                    continue
                success_rate = stat["finished"] / stat["attempts"] if stat["attempts"] > 0 else 0
                avg_time = stat["total_time_s"] / stat["finished"] if stat["finished"] > 0 else 0
                if kind in card.measured:
                    card.measured[kind].update({
                        "success_rate": success_rate,
                        "avg_time_s": avg_time,
                        "attempts": stat["attempts"],
                        "finished": stat["finished"],
                        "failed": stat["failed"],
                        "stalled": stat["stalled"],
                        "provider_failure": stat["provider_failure"],
                        "review_sent_back": stat["review_sent_back"],
                        "review_accepted": stat["review_accepted"],
                        "rework_rounds": stat["rework_rounds"],
                        "source": "measured",
                        "samples": stat["attempts"],
                    })
                else:
                    card.measured[kind] = {
                        "success_rate": success_rate,
                        "avg_time_s": avg_time,
                        "attempts": stat["attempts"],
                        "finished": stat["finished"],
                        "failed": stat["failed"],
                        "stalled": stat["stalled"],
                        "provider_failure": stat["provider_failure"],
                        "review_sent_back": stat["review_sent_back"],
                        "review_accepted": stat["review_accepted"],
                        "rework_rounds": stat["rework_rounds"],
                        "source": "measured",
                        "samples": stat["attempts"],
                    }

    def _load_track_record(self) -> None:
        """Load track record from our own jobs using scoring.py functions."""
        try:
            track = job_track_record(self.store)
            reference = track_reference(track)
            for route_id, card in self._cards.items():
                key = track_key(card.native_id or route_id)
                record = track.get(key)
                if record:
                    card.measured["track"] = {
                        "minutes": record.minutes,
                        "jobs": record.jobs,
                        "finished": record.finished,
                        "fallthroughs": record.fallthroughs,
                        "expected_minutes_per_finished_job": record.expected_minutes(reference),
                        "points": track_points(record, reference),
                        "source": "track_record",
                        "samples": record.finished,
                    }
        except Exception as e:
            log.warning("Failed to load track record: %s", e)

    def _compute_ratings(self) -> None:
        """Compute skill ratings with Bayesian shrinkage towards family strength.

        Formula: (mean * samples + prior * 5) / (samples + 5), where mean is the
        sample-weighted mean of all evidence and every score is on the 0-100
        scale. Prior comes from family strength order via strength_rank.
        """
        # Load track record for utility points
        track = job_track_record(self.store)
        track_reference(track)

        # Now compute each card's rating per skill with shrinkage
        for card in self._cards.values():
            if not card.is_usable():
                continue
            family = card.family or "unknown"

            for skill in SKILLS:
                # Gather evidence for this card+skill as (score, samples, source)
                evidence: list[tuple[float, int, str]] = []

                # Check measured data for relevant kinds
                for kind, measured in card.measured.items():
                    if KIND_TO_SKILL.get(kind) != skill:
                        continue
                    # Score from scores table (highest priority)
                    if "score" in measured and measured["score"] is not None:
                        evidence.append((measured["score"], measured.get("samples", 1), measured.get("source", "scoring")))
                    # Normalized score from observations
                    elif "normalized_score" in measured and measured["normalized_score"] is not None:
                        evidence.append((measured["normalized_score"], measured.get("sample_size", 1), measured.get("source_type", "observation")))
                    # Raw value from observations as fallback
                    elif "raw_value" in measured and measured["raw_value"] is not None:
                        evidence.append((measured["raw_value"], measured.get("sample_size", 1), measured.get("source_type", "observation")))
                    # Also use success_rate as evidence (0-100 scale)
                    if "success_rate" in measured:
                        evidence.append((measured["success_rate"] * 100, measured.get("attempts", 1), "measured_success_rate"))

                # Track record points (from our own jobs)
                if "track" in card.measured:
                    track_points_val = card.measured["track"].get("points", 0)
                    if track_points_val != 0:
                        # Convert track points (-30 to +15) to 0-100 scale contribution
                        track_score = 50 + (track_points_val / 45.0) * 50
                        track_score = max(0, min(100, track_score))
                        evidence.append((track_score, card.measured["track"].get("finished", 1), "track_record"))

                # Family prior from strength order using strength_rank
                kind_for_rank = next((k for k, v in KIND_TO_SKILL.items() if v == skill), "backend_agentic")
                rank = strength_rank(kind_for_rank, {"family": family, "native_id": family})
                order = STRENGTH_ORDER.get(kind_for_rank, ())
                order_len = max(1, len(order) + 1)
                # If family not in strength order, use DEFAULT_PRIOR; otherwise compute from rank
                if rank >= len(order):
                    family_prior_score = DEFAULT_PRIOR.get(skill, 50)
                else:
                    family_prior_score = 100 - rank * 100 // order_len
                # Clamp family prior between 30 and 70
                family_prior_score = max(FAMILY_PRIOR_MIN, min(FAMILY_PRIOR_MAX, family_prior_score))

                # Compute sample-weighted mean of all evidence, then apply single shrinkage
                if evidence:
                    total_weighted = 0.0
                    total_samples = 0
                    sources = []
                    for score, samples, src in evidence:
                        total_weighted += score * samples
                        total_samples += samples
                        sources.append(src)
                    mean_score = total_weighted / total_samples if total_samples > 0 else family_prior_score
                    # Single shrinkage: (mean * samples + prior * 5) / (samples + 5)
                    final_score = (mean_score * total_samples + family_prior_score * PRIOR_WEIGHT) / (total_samples + PRIOR_WEIGHT)
                    evidence_samples = total_samples
                    source = ", ".join(set(sources))
                    evidence_str = f"Based on {evidence_samples} samples from {source}, mean {mean_score:.0f}, pulled toward family '{family}' prior of {family_prior_score:.0f}."
                else:
                    final_score = family_prior_score
                    evidence_samples = 0
                    source = "family_prior"
                    evidence_str = f"No direct measurements; using family '{family}' prior of {family_prior_score:.0f}."

                confidence = min(1.0, evidence_samples / (evidence_samples + PRIOR_WEIGHT))

                card.ratings[skill] = {
                    "score": round(final_score, 1),
                    "confidence": round(confidence, 2),
                    "source": source,
                    "evidence": evidence_str,
                    "samples": evidence_samples,
                    "family_prior": family_prior_score,
                }

            # Compute review skill specifically from how reviews held up
            self._compute_review_skill_from_reviews(card)

    def _compute_review_skill_from_reviews(self, card: ModelCard) -> None:
        """Compute review skill from how this route's reviews held up.

        An approval that a person then rejected counts against it.
        One that a person accepted counts for it.
        No data: use family's normal rating via strength_rank, and say so.
        """
        # Get reviews where this ROUTE was the REVIEWER (per-route, not per-model)
        review_rows = self.store.fetchall(
            """
            SELECT r.decision, r.job_id, r.round, j.state as job_state
            FROM reviews r
            JOIN jobs j ON j.id = r.job_id
            WHERE r.reviewer_route_id = ?
            """,
            (card.route_id,)
        )

        family = card.family or "unknown"
        # Family prior from strength order - review skill uses backend_agentic as default kind
        kind_for_rank = next((k for k, v in KIND_TO_SKILL.items() if v == "review"), "backend_agentic")
        rank = strength_rank(kind_for_rank, {"family": family, "native_id": family})
        order = STRENGTH_ORDER.get(kind_for_rank, ())
        order_len = max(1, len(order) + 1)
        # If family not in strength order, use DEFAULT_PRIOR; otherwise compute from rank
        if rank >= len(order):
            family_prior_score = DEFAULT_PRIOR.get("review", 50)
        else:
            family_prior_score = 100 - rank * 100 // order_len
        # Clamp family prior between 30 and 70
        family_prior_score = max(FAMILY_PRIOR_MIN, min(FAMILY_PRIOR_MAX, family_prior_score))

        if not review_rows:
            # No review data - use family prior and note it
            card.ratings["review"] = {
                "score": round(family_prior_score, 1),
                "confidence": 0.0,
                "source": "family_prior",
                "evidence": f"No review history; using family '{family}' prior of {family_prior_score:.0f}.",
                "samples": 0,
                "family_prior": family_prior_score,
            }
            return

        # Count how reviews held up
        held_up = 0  # person accepted
        overturned = 0  # person rejected
        total_reviews = 0

        for row in review_rows:
            decision = str(row["decision"] or "")
            job_state = str(row["job_state"] or "")
            total_reviews += 1

            # AI reviewer approval that was later accepted by person
            if decision in ("ai_reviewed_committed", "approved") and job_state == "done":
                held_up += 1
            # AI reviewer approval that was rejected by person
            elif decision in ("ai_reviewed_committed", "approved") and job_state in ("awaiting_review", "failed"):
                overturned += 1
            # AI found issues - person agreed (accepted_with_fixes or committed_and_pushed after fixup)
            elif (decision == "ai_issues_found" and job_state in ("done", "awaiting_review")) or decision == "accepted" or decision == "committed_and_pushed":
                held_up += 1
            elif decision == "rejected":
                overturned += 1

        if total_reviews == 0:
            return

        # Score: Wilson lower bound of held_up proportion, scaled to 0-100
        # This gives a margin that shrinks with more samples
        evidence_score = wilson_lower_bound(held_up, total_reviews)
        evidence_samples = total_reviews

        shrunk_score = (evidence_score * evidence_samples + family_prior_score * PRIOR_WEIGHT) / (evidence_samples + PRIOR_WEIGHT)

        confidence = min(1.0, evidence_samples / (evidence_samples + PRIOR_WEIGHT))
        source = "review_history"
        evidence = f"Based on {total_reviews} reviews: {held_up} held up, {overturned} overturned. Wilson lower bound {evidence_score:.0f}, pulled toward family prior {family_prior_score:.0f}."

        card.ratings["review"] = {
            "score": round(shrunk_score, 1),
            "confidence": round(confidence, 2),
            "source": source,
            "evidence": evidence,
            "samples": evidence_samples,
            "family_prior": family_prior_score,
        }

    def _build_orchestrator_card(self) -> None:
        """Build the orchestrator's self-knowledge card.

        Uses CURATOR_ORCHESTRATOR_ROUTE if set. If not set, falls back to finding
        the route Curator really uses as local orchestrator/reviewer. says "none" only
        when there is truly no route.
        """
        # Use orchestrator_route_id passed in (from CURATOR_ORCHESTRATOR_ROUTE)
        if self.orchestrator_route_id:
            # Find the orchestrator's card
            orch_card = None
            for card in self._cards.values():
                if card.route_id == self.orchestrator_route_id:
                    orch_card = card
                    break

            if not orch_card:
                self._orchestrator_card = OrchestratorCard(model_id="not set")
                return

            # Get available models summary
            available = self.get_available_models_summary()

            self._orchestrator_card = OrchestratorCard(
                model_id=orch_card.model_id,
                route_id=orch_card.route_id,
                context_size=orch_card.context_tokens or 8192,
                ratings=orch_card.ratings,
                available_models=available,
            )
            return

        # Fallback: find the best route Curator really uses as local orchestrator/reviewer
        # Look for the first available, enabled model with a rating
        best_route_id = None
        best_rating = -1.0
        for card in self._cards.values():
            if card.is_usable():
                rating = card.get_rating("review") or 0.0
                if rating > best_rating:
                    best_rating = rating
                    best_route_id = card.route_id

        if best_route_id:
            orch_card = self._cards.get(best_route_id)
            if orch_card:
                # Get available models summary for the fallback case
                available = self.get_available_models_summary()
                self._orchestrator_card = OrchestratorCard(
                    model_id=orch_card.model_id,
                    route_id=orch_card.route_id,
                    context_size=orch_card.context_tokens or 8192,
                    ratings=orch_card.ratings,
                    available_models=available,
                )
                return

        # Truly none available
        self._orchestrator_card = OrchestratorCard(model_id="none")

        # Find the orchestrator's card
        orch_card = None
        for card in self._cards.values():
            if card.route_id == self.orchestrator_route_id:
                orch_card = card
                break

        if not orch_card:
            self._orchestrator_card = OrchestratorCard(model_id="not set")
            return

        # Get available models summary
        available = self.get_available_models_summary()

        self._orchestrator_card = OrchestratorCard(
            model_id=orch_card.model_id,
            route_id=orch_card.route_id,
            context_size=orch_card.context_tokens or 8192,
            ratings=orch_card.ratings,
            weak_points=orch_card.weak_points,
            available_models=available,
        )

    def get_available_models_summary(self) -> list[dict[str, Any]]:
        """Get a summary of models available now, for the orchestrator card."""
        summary = []
        for card in self._cards.values():
            if not card.is_usable():
                continue
            available_now = card.is_available_now()
            summary.append({
                "model_id": card.model_id,
                "route_id": card.route_id,
                "native_id": card.native_id,
                "provider_id": card.provider_id,
                "family": card.family,
                "context_tokens": card.context_tokens,
                "tool_support": card.tool_support,
                "vision": card.vision,
                "free": card.free,
                "privacy_class": card.privacy_class,
                "available_now": available_now,
                "is_cooling": card.is_cooling,
                "cooling_until": card.cooling_until,
                "ratings": {k: v.get("score") for k, v in card.ratings.items()},
            })
        return summary

    def get_model_card(self, model_id: str) -> ModelCard | None:
        """Get a model card by model_id (returns first route's card for this model)."""
        route_ids = self._cards_by_model.get(model_id, [])
        if route_ids:
            return self._cards.get(route_ids[0])
        return None

    def get_model_cards(self, model_id: str) -> list[ModelCard]:
        """Get all model cards for a given model_id (multiple routes per model)."""
        return [self._cards[rid] for rid in self._cards_by_model.get(model_id, []) if rid in self._cards]

    def get_card_by_route(self, route_id: str) -> ModelCard | None:
        """Get a model card by route_id."""
        return self._cards.get(route_id)

    def get_all_cards(self) -> dict[str, ModelCard]:
        """Get all model cards (keyed by route_id)."""
        return self._cards

    def get_orchestrator_card(self) -> OrchestratorCard | None:
        """Get the orchestrator card."""
        return self._orchestrator_card



    def _model_reason(self, card: ModelCard) -> str:
        """Generate a short reason for a model, e.g. review stats."""
        # Try to get review held_up count from measured data or ratings
        review_detail = card.get_rating_detail("review")
        if review_detail and "held_up" in review_detail:
            held = review_detail["held_up"]
            total = review_detail.get("total", held + 1)
            if total > 0 and held < total:
                return f"{held} of {total} reviews held up"
        # Fall back to rating info
        rating = card.get_rating("review")
        if rating and rating > 0:
            return f"rating {rating:.0f}"
        return ""

    def _model_summary_line(self, card: ModelCard) -> str:
        """Generate a summary line for a model: readable name, route, free/paid, rating."""
        # Use native_id as readable name (e.g. "qwen3.6-35b-a3b:q4_k_m")
        readable = card.native_id or card.model_id or "unknown"
        free_mark = " free" if card.free else " paid"
        rating = card.get_rating("review") or 0
        stealth_mark = " stealth" if card.stealth else ""
        return f"{readable} ({card.route_id}){free_mark}{stealth_mark} [{rating:.0f}]"

    def to_text_form(self, max_chars: int = 6000) -> str:
        """Generate a short text form for orchestrator: who am I, best 5 open per skill,
        best 5 coming back soon with time. Within 6000 chars. Not the whole catalog."""
        lines = []

        # Orchestrator identity - use passed orchestrator_route_id, not env
        if self._orchestrator_card and self.orchestrator_route_id:
            lines.append(f"ORCHESTRATOR: {self._orchestrator_card.model_id}")
            lines.append(f"  Context: {self._orchestrator_card.context_size} tokens")
            rating_parts = [f"{k}={v.get('score', '?')}" for k, v in self._orchestrator_card.ratings.items()]
            lines.append(f"  Ratings: {', '.join(rating_parts)}")
            if self._orchestrator_card.weak_points:
                lines.append(f"  Weak points: {', '.join(self._orchestrator_card.weak_points)}")
        else:
            lines.append("ORCHESTRATOR: not set")
        lines.append("")

        # Get usable, available cards grouped by skill
        usable_cards = [c for c in self._cards.values() if c.is_usable()]

        # For each skill, show best 5 open now, then best 5 cooling with time
        for skill in SKILLS:
            # Filter cards that have this skill rating
            skill_cards = [c for c in usable_cards if c.get_rating(skill) is not None]

            # Open now (available)
            open_now = [c for c in skill_cards if c.is_available_now()]
            open_now.sort(key=lambda c: c.get_rating(skill) or 0, reverse=True)

            # Cooling (coming back soon)
            cooling = [c for c in skill_cards if c.is_cooling and c.cooling_until]
            cooling.sort(key=lambda c: c.cooling_until or "")

            lines.append(f"{skill.upper()}:")

            # Best 5 open now
            for card in open_now[:5]:
                line = self._model_summary_line(card)
                # Add reason if available
                reason = self._model_reason(card)
                if reason:
                    line += f" ({reason})"
                lines.append(f"  {line}")

            # Best 5 coming back soon (independent of open count)
            for card in cooling[:5]:
                line = self._model_summary_line(card)
                reason = self._model_reason(card)
                if reason:
                    line += f" ({reason})"
                lines.append(f"  {line}")

            if not open_now and not cooling:
                lines.append("  (none)")

            lines.append("")

        text = "\n".join(lines)
        if len(text) > max_chars:
            marker = "\n...[truncated]"
            text = text[:max_chars - len(marker)] + marker
        return text

    def to_json(self) -> dict[str, Any]:
        """Serialize roster to JSON for API."""
        return {
            "orchestrator": self._orchestrator_card.as_dict() if self._orchestrator_card else None,
            "models": {mid: card.as_dict() for mid, card in self._cards.items()},
            "updated_at": utc_now_iso(),
        }


def create_roster(store: Store, curator_api: Any, orchestrator_route_id: str | None = None) -> ModelRoster:
    """Factory function to create a ModelRoster."""
    return ModelRoster(store, curator_api, orchestrator_route_id)

