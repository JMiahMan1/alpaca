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
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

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
}

# Family strength priors (from scoring.py STRENGTH_ORDER)
# These are the baseline ratings per family per skill before any measurements
FAMILY_PRIORS: dict[str, dict[str, float]] = {
    "deepseek-v4.1-flash": {"coding": 75, "review": 70, "planning": 75, "long_context": 70, "vision": 40},
    "kimi-k3": {"coding": 70, "review": 65, "planning": 70, "long_context": 65, "vision": 35},
    "glm-5.3": {"coding": 72, "review": 68, "planning": 72, "long_context": 68, "vision": 35},
    "flint": {"coding": 80, "review": 75, "planning": 78, "long_context": 70, "vision": 35},
    "nemotron": {"coding": 70, "review": 75, "planning": 80, "long_context": 85, "vision": 40},
    "nemotron-3-ultra": {"coding": 75, "review": 80, "planning": 85, "long_context": 90, "vision": 40},
    "gemini": {"coding": 68, "review": 65, "planning": 70, "long_context": 75, "vision": 45},
    "north-mini": {"coding": 45, "review": 40, "planning": 40, "long_context": 40, "vision": 30},
    "qwen3": {"coding": 65, "review": 60, "planning": 62, "long_context": 60, "vision": 50},
    "qwen4": {"coding": 72, "review": 68, "planning": 70, "long_context": 75, "vision": 55},
    "llama": {"coding": 60, "review": 55, "planning": 58, "long_context": 60, "vision": 35},
    "local": {"coding": 65, "review": 60, "planning": 65, "long_context": 60, "vision": 40},
}

DEFAULT_PRIOR: dict[str, float] = {"coding": 50, "review": 50, "planning": 50, "long_context": 50, "vision": 30}


def _family_of(native_id: str) -> str:
    """Extract family from native_id, matching scoring.py logic."""
    family = native_id.split(":")[0]
    for prefix in ("opencode/", "openrouter/", "nvidia/", "google/", "orcarouter/", "cohere/", "cline-pass/", "cloudflare-workers-ai/", "local/"):
        family = family.removeprefix(prefix)
    return family


def _get_family_prior(family: str) -> dict[str, float]:
    """Get prior ratings for a family, with fuzzy matching."""
    family_lower = family.lower()
    for key, priors in FAMILY_PRIORS.items():
        if key.lower() in family_lower or family_lower in key.lower():
            return priors
    return DEFAULT_PRIOR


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
        self._cards: dict[str, ModelCard] = {}
        self._orchestrator_card: OrchestratorCard | None = None
        self._family_stats: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        self._load_cards()

    def _load_cards(self) -> None:
        """Load model cards from database routes table."""
        routes = self.curator.catalog.routes()
        for route in routes:
            route_id = str(route["id"])
            model_id = str(route.get("model_id") or route.get("native_id") or route_id)
            card = self._build_card_from_route(route)
            self._cards[model_id] = card

        # Load measured data from observations, scores, attempts, reviews
        self._load_measured_data()

        # Compute ratings with Bayesian shrinkage
        self._compute_ratings()

        # Build orchestrator card
        self._build_orchestrator_card()

    def _build_card_from_route(self, route: dict[str, Any]) -> ModelCard:
        """Build a ModelCard from a route record (real columns only)."""
        model_id = str(route.get("model_id") or route.get("native_id") or route["id"])
        native_id = str(route.get("native_id") or "")
        family = str(route.get("family") or _family_of(native_id))
        card_json = route.get("card_json")
        card_data = {}
        if card_json:
            with contextlib.suppress(json.JSONDecodeError):
                card_data = json.loads(card_json)

        # Get probe state
        probe_state = None
        is_cooling = False
        cooling_until = None
        try:
            state = self.curator.probes.state_for(str(route["id"]))
            probe_state = {
                "text_state": state.text_state,
                "tool_state": state.tool_state,
                "text_reset_at": state.text_reset_at,
                "tool_reset_at": state.tool_reset_at,
                "text_at": state.text_at,
                "tool_at": state.tool_at,
            }
            # Check cooling from route_health
            health = self.store.fetchone(
                "SELECT cooldown_until FROM route_health WHERE route_id=?",
                (str(route["id"]),)
            )
            if health and health.get("cooldown_until"):
                is_cooling = True
                cooling_until = health["cooldown_until"]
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
        # Load scores (from scoring.py)
        score_rows = self.store.fetchall(
            "SELECT model_id, kind, score, confidence, source_count, scoring_version, computed_at FROM scores"
        )
        for row in score_rows:
            model_id = str(row["model_id"])
            kind = str(row["kind"])
            if model_id in self._cards:
                card = self._cards[model_id]
                card.measured[kind] = {
                    "score": row["score"],
                    "confidence": row["confidence"],
                    "source_count": row["source_count"],
                    "scoring_version": row["scoring_version"],
                    "computed_at": row["computed_at"],
                    "source": "scoring",
                    "samples": row["source_count"],
                }

        # Load observations
        obs_rows = self.store.fetchall(
            "SELECT model_id, kind, source_type, source_id, raw_value, normalized_score, sample_size, grader_version, metadata_json, created_at FROM observations"
        )
        for row in obs_rows:
            model_id = str(row["model_id"])
            kind = str(row["kind"])
            if model_id in self._cards:
                card = self._cards[model_id]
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

        # Load job outcomes (attempts, reviews)
        self._load_job_outcomes()

    def _load_job_outcomes(self) -> None:
        """Load measured job outcomes per model per kind."""
        # Get attempts with their route and job outcome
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

        # Aggregate per model per kind
        stats: dict[str, dict[str, dict[str, Any]]] = defaultdict(lambda: defaultdict(lambda: {
            "attempts": 0,
            "finished": 0,
            "failed": 0,
            "stalled": 0,
            "review_sent_back": 0,
            "rework_rounds": 0,
            "total_time_s": 0.0,
            "samples": 0,
        }))

        # Also load reviews for rework rounds
        review_rows = self.store.fetchall(
            """
            SELECT r.job_id, r.round, r.decision, r.reviewer_route_id, r.created_at,
                   a.route_id as worker_route_id
            FROM reviews r
            LEFT JOIN attempts a ON a.job_id = r.job_id AND a.attempt_number = r.round
            WHERE r.decision IS NOT NULL
            """
        )

        review_by_job: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for rr in review_rows:
            review_by_job[str(rr["job_id"])].append(dict(rr))

        for row in rows:
            model_id = str(row["model_id"] or row["native_id"] or "")
            if not model_id or model_id not in self._cards:
                continue
            kind = str(row["kind"] or "unknown")
            stat = stats[model_id][kind]
            stat["attempts"] += 1
            stat["samples"] += 1

            error_class = str(row["error_class"] or "")
            if error_class == "ok":
                stat["finished"] += 1
            elif error_class in ("stalled", "looping", "timeout"):
                stat["stalled"] += 1
            else:
                stat["failed"] += 1

            # Time
            try:
                start = datetime.fromisoformat(str(row["started_at"]).replace("Z", "+00:00"))
                end = datetime.fromisoformat(str(row["ended_at"]).replace("Z", "+00:00"))
                stat["total_time_s"] += (end - start).total_seconds()
            except Exception:
                pass

            # Reviews
            job_id = str(row["job_id"])
            if job_id in review_by_job:
                reviews = review_by_job[job_id]
                for rev in reviews:
                    if rev.get("decision") in ("needs_fixes", "rejected"):
                        stat["review_sent_back"] += 1
                    if rev.get("round", 0) > 1:
                        stat["rework_rounds"] += rev.get("round", 1) - 1

        # Write measured data to cards
        for model_id, kinds in stats.items():
            card = self._cards.get(model_id)
            if not card:
                continue
            for kind, stat in kinds.items():
                if stat["attempts"] == 0:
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
                        "review_sent_back": stat["review_sent_back"],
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
                        "review_sent_back": stat["review_sent_back"],
                        "rework_rounds": stat["rework_rounds"],
                        "source": "measured",
                        "samples": stat["attempts"],
                    }

    def _compute_ratings(self) -> None:
        """Compute skill ratings with Bayesian shrinkage towards family prior."""
        # First, collect all measured scores per family per skill
        family_skill_scores: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

        for card in self._cards.values():
            if not card.is_usable():
                continue
            family = card.family or "unknown"
            for kind, measured in card.measured.items():
                skill = KIND_TO_SKILL.get(kind)
                if not skill:
                    continue
                # Use score from scores table
                if "score" in measured and measured["score"] is not None:
                    family_skill_scores[family][skill].append(measured["score"])
                # Also use normalized_score from observations
                elif "normalized_score" in measured and measured["normalized_score"] is not None:
                    family_skill_scores[family][skill].append(measured["normalized_score"])
                # Or raw_value as fallback
                elif "raw_value" in measured and measured["raw_value"] is not None:
                    family_skill_scores[family][skill].append(measured["raw_value"])

        # Compute family averages
        family_avg: dict[str, dict[str, float]] = {}
        for family, skills in family_skill_scores.items():
            family_avg[family] = {}
            for skill, scores in skills.items():
                if scores:
                    family_avg[family][skill] = sum(scores) / len(scores)

        # Now compute each card's rating per skill with shrinkage
        for card in self._cards.values():
            if not card.is_usable():
                continue
            family = card.family or "unknown"
            prior = _get_family_prior(family)

            for skill in SKILLS:
                # Gather evidence for this card+skill
                evidence_scores = []
                evidence_sources = []
                evidence_samples = 0

                # Check measured data for relevant kinds
                for kind, measured in card.measured.items():
                    if KIND_TO_SKILL.get(kind) != skill:
                        continue
                    # Score from scores table (highest priority)
                    if "score" in measured and measured["score"] is not None:
                        evidence_scores.append(measured["score"])
                        evidence_sources.append(measured.get("source", "unknown"))
                        evidence_samples += measured.get("samples", 1)
                    # Normalized score from observations
                    elif "normalized_score" in measured and measured["normalized_score"] is not None:
                        evidence_scores.append(measured["normalized_score"])
                        evidence_sources.append(measured.get("source_type", "observation"))
                        evidence_samples += measured.get("sample_size", 1)
                    # Raw value from observations as fallback
                    elif "raw_value" in measured and measured["raw_value"] is not None:
                        evidence_scores.append(measured["raw_value"])
                        evidence_sources.append(measured.get("source_type", "observation"))
                        evidence_samples += measured.get("sample_size", 1)
                    # Also use success_rate as evidence (0-100 scale)
                    if "success_rate" in measured:
                        evidence_scores.append(measured["success_rate"] * 100)
                        evidence_sources.append("measured_success_rate")
                        evidence_samples += measured.get("attempts", 1)

                # Bayesian shrinkage: weighted average of evidence and family prior
                family_prior_score = prior.get(skill, 50)
                family_prior_weight = 5  # equivalent to 5 samples of prior

                if evidence_scores:
                    evidence_weight = evidence_samples
                    shrunk_score = (sum(evidence_scores) + family_prior_score * family_prior_weight) / (evidence_weight + family_prior_weight)
                else:
                    shrunk_score = family_prior_score
                    evidence_weight = 0

                confidence = min(1.0, evidence_weight / (evidence_weight + family_prior_weight))
                source = ", ".join(set(evidence_sources)) if evidence_sources else "family_prior"

                # Generate evidence sentence
                if evidence_scores:
                    evidence = f"Based on {evidence_weight} samples from {source}, pulled toward family '{family}' prior of {family_prior_score:.0f}."
                else:
                    evidence = f"No direct measurements; using family '{family}' prior of {family_prior_score:.0f}."

                card.ratings[skill] = {
                    "score": round(shrunk_score, 1),
                    "confidence": round(confidence, 2),
                    "source": source,
                    "evidence": evidence,
                    "samples": evidence_weight,
                    "family_prior": family_prior_score,
                }

    def _build_orchestrator_card(self) -> None:
        """Build the orchestrator's self-knowledge card."""
        if not self.orchestrator_route_id:
            # Try to find a local route as default orchestrator
            for card in self._cards.values():
                if card.privacy_class == "local" and card.is_usable():
                    self.orchestrator_route_id = card.route_id
                    break

        if not self.orchestrator_route_id:
            self._orchestrator_card = OrchestratorCard(model_id="unknown")
            return

        # Find the orchestrator's card
        orch_card = None
        for card in self._cards.values():
            if card.route_id == self.orchestrator_route_id:
                orch_card = card
                break

        if not orch_card:
            self._orchestrator_card = OrchestratorCard(model_id="unknown")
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
        """Get a model card by model_id."""
        return self._cards.get(model_id)

    def get_all_cards(self) -> dict[str, ModelCard]:
        """Get all model cards."""
        return self._cards

    def get_orchestrator_card(self) -> OrchestratorCard | None:
        """Get the orchestrator card."""
        return self._orchestrator_card

    def select_reviewer(self, job: dict[str, Any], author_model_id: str) -> ModelCard | None:
        """Select a reviewer: higher review rating than author, different model, available now.

        When none is open, wait (return None), do not accept a weaker one silently.
        """
        author_card = self._cards.get(author_model_id)
        author_review_rating = author_card.get_rating("review") if author_card else 0.0
        if author_review_rating is None:
            author_review_rating = 0.0

        # Get orchestrator review rating too
        orch_review_rating = 0.0
        if self._orchestrator_card:
            orch_review_rating = self._orchestrator_card.get_rating("review") or 0.0
            if orch_review_rating is None:
                orch_review_rating = 0.0

        min_review_rating = max(author_review_rating, orch_review_rating)

        # Find candidates: available, different from author, review rating > min
        candidates = []
        for card in self._cards.values():
            if not card.is_usable():
                continue
            if not card.is_available_now():
                continue
            if card.model_id == author_model_id:
                continue
            review_rating = card.get_rating("review") or 0.0
            if review_rating is None:
                review_rating = 0.0
            if review_rating > min_review_rating:
                # Prefer different family
                candidates.append((review_rating, card.family != (author_card.family if author_card else ""), card))

        if not candidates:
            return None

        # Sort by review rating desc, then prefer different family
        candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return candidates[0][2]

    def select_risky_reviewers(self, job: dict[str, Any], author_model_id: str) -> list[ModelCard]:
        """Select two reviewers for risky changes. A serious finding from one is enough."""
        reviewers = []
        # First reviewer: highest review rating, not author
        first = self.select_reviewer(job, author_model_id)
        if first:
            reviewers.append(first)

        # Second reviewer: next highest, not author, not first
        author_card = self._cards.get(author_model_id)
        author_review_rating = author_card.get_rating("review") if author_card else 0.0
        if author_review_rating is None:
            author_review_rating = 0.0
        orch_review_rating = self._orchestrator_card.get_rating("review") if self._orchestrator_card else 0.0
        if orch_review_rating is None:
            orch_review_rating = 0.0
        min_review_rating = max(author_review_rating, orch_review_rating)

        candidates = []
        for card in self._cards.values():
            if not card.is_usable() or not card.is_available_now():
                continue
            if card.model_id == author_model_id or (first and card.model_id == first.model_id):
                continue
            review_rating = card.get_rating("review") or 0.0
            if review_rating is None:
                review_rating = 0.0
            if review_rating > min_review_rating:
                candidates.append((review_rating, card.family != (author_card.family if author_card else ""), card))

        candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
        if candidates:
            reviewers.append(candidates[0][2])

        return reviewers

    def choose_worker(self, job: dict[str, Any], previous_failure: bool = False) -> ModelCard | None:
        """Choose the smallest open model rated enough for this task.

        After a failure, choose a higher-rated one.
        Quick local calls for orchestration do not block/evict.
        Local models as workers only when all free online accounts used up.
        """
        kind = job.get("kind", "backend_agentic")
        privacy = job.get("privacy", "private")
        skill = KIND_TO_SKILL.get(kind, "coding")

        # Get available models
        available = []
        for card in self._cards.values():
            if not card.is_usable():
                continue
            if not card.is_available_now():
                continue
            if privacy == "private" and card.privacy_class != "local":
                continue
            rating = card.get_rating(skill) or 0
            min_rating = 60 if previous_failure else 50
            if rating >= min_rating:
                available.append(card)

        if not available:
            return None

        # Sort by rating ascending for "smallest adequate" (but descending for retry)
        def rating_key(card: ModelCard) -> float:
            val = card.get_rating(skill) or 0
            if isinstance(val, (int, float)):
                return float(val)
            return 0.0

        available.sort(key=rating_key, reverse=previous_failure)

        # Prefer free online first, local last (unless privacy=private)
        if privacy == "private":
            return available[0]

        online = [c for c in available if c.privacy_class != "local"]
        local = [c for c in available if c.privacy_class == "local"]

        if (online and not previous_failure) or online:
            return online[0]
        elif local:
            return local[0]

        return None

    def is_risky_change(self, job: dict[str, Any]) -> bool:
        """Check if a job involves risky changes requiring two reviewers."""
        brief = str(job.get("brief_path") or "").lower()
        title = str(job.get("title") or "").lower()
        text = brief + " " + title
        risky_keywords = (
            "login", "permissions", "alarms", "payments", "deletion",
            "migrations", "private_data", "auth", "security", "encryption", "secrets"
        )
        return any(risk in text for risk in risky_keywords)

    def can_self_approve(self, job: dict[str, Any], worker_model_id: str) -> tuple[bool, str]:
        """Check if orchestrator can approve work directly (never for its own output)."""
        if self._orchestrator_card and worker_model_id == self._orchestrator_card.model_id:
            return False, "orchestrator cannot review its own output"

        worker_card = self._cards.get(worker_model_id)
        if not worker_card or not self._orchestrator_card:
            return False, "missing model cards"

        worker_review = worker_card.get_rating("review") or 0
        orch_review = self._orchestrator_card.get_rating("review") or 0

        if worker_review > orch_review:
            return False, f"worker model rated higher for review ({worker_review:.0f} > {orch_review:.0f})"

        return True, "ok"

    def to_text_form(self, max_chars: int = 8000) -> str:
        """Generate a short text form that fits in 8k context for orchestrator."""
        lines = []

        # Orchestrator identity
        if self._orchestrator_card:
            lines.append(f"ORCHESTRATOR: {self._orchestrator_card.model_id}")
            lines.append(f"  Context: {self._orchestrator_card.context_size} tokens")
            rating_parts = [f"{k}={v.get('score', '?')}" for k, v in self._orchestrator_card.ratings.items()]
            lines.append(f"  Ratings: {', '.join(rating_parts)}")
            if self._orchestrator_card.weak_points:
                lines.append(f"  Weak points: {', '.join(self._orchestrator_card.weak_points)}")
            lines.append("")

        # Available models
        lines.append("AVAILABLE MODELS:")
        for card in self._cards.values():
            if not card.is_usable():
                continue
            status = "OPEN" if card.is_available_now() else ("COOLING" if card.is_cooling else "UNAVAILABLE")
            rating_parts = [f"{k}={v.get('score', '?')}" for k, v in card.ratings.items()]
            rating_str = ", ".join(rating_parts)
            lines.append(f"  {card.model_id} ({card.provider_id}) [{status}]")
            lines.append(f"    Context: {card.context_tokens or '?'}k, Tool: {card.tool_support}, Vision: {card.vision}, Free: {card.free}")
            lines.append(f"    Ratings: {rating_str}")
            if card.weak_points:
                lines.append(f"    Weak: {', '.join(card.weak_points)}")
            if card.cooling_until:
                lines.append(f"    Free at: {card.cooling_until}")

        text = "\n".join(lines)
        if len(text) > max_chars:
            # Reserve space for truncation marker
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

