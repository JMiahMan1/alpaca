"""Routing policy: privacy, free-first, the paid guard, and hard filters.

Selection is deterministic for a fixed catalog, policy, scoring version, and
request. Caller-supplied privacy, free-only, cost, context, and vision
constraints are authoritative; nothing here can relax one.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from .compact import compact_selection_row
from .probes import RouteProbeState
from .provider_status import provider_vision_caveat
from .router import MAX_COOLDOWN_S
from .scoring import (
    KINDS,
    LOOP_WINDOW_DAYS,
    NOWORK_MOSTLY_RATE,
    NOWORK_WINDOW_DAYS,
    SCORING_VERSION,
    STRENGTH_ORDER,
    Candidate,
    Score,
    catalog_family_index,
    family_of_route,
    is_free_route,
    job_track_record,
    loop_record,
    no_work_record,
    rank_candidates,
    seed_observations,
    track_key,
)
from .store import Store, iso_to_epoch, new_id, utc_now_iso

POLICY_VERSION = 1

LOCAL_ADAPTER = "local_proxy"

# The only initially allowed paid last resorts, in order (section 6.2).
PAID_LAST_RESORTS: tuple[tuple[str, str], ...] = (
    ("openrouter", "openrouter/deepseek/deepseek-v4.1-flash-1017"),
    ("cline_pass", "cline-pass/cline-pass/deepseek-v4.1-flash-1017"),
)

# Observed 2026-12-02 prices per million tokens, re-read before dispatch.
PAID_LAST_RESORT_PRICES: dict[str, tuple[int, int]] = {
    "openrouter/deepseek/deepseek-v4.1-flash-1017": (20_000, 200_000),  # $0.02 in / $0.20 out
    "cline-pass/cline-pass/deepseek-v4.1-flash-1017": (150_000, 600_000),  # $0.15 in / $0.60 out
}

# Exclusion reason codes. A score can never explain away an exclusion.
EXCLUSION_REASONS = (
    "denied",
    "tombstoned",
    "disabled",
    "privacy_ineligible",
    "non_vision",
    "insufficient_context",
    "tool_incompatible",
    "not_healthy",
    "over_budget",
    "paid_not_approved",
    "unknown_health",
    "below_capability_floor",
    "max_request_too_small",
)

# A route that can only take a small request is not fit for agent jobs: it
# is usable for short structured calls (reviews, classification) only. Agent
# jobs need a larger request surface, so a route with a small recorded limit
# is excluded from them and stays available to chat/structured calls.
MIN_AGENT_JOB_REQUEST_TOKENS = 8192


# Families considered weak/small models that should not be used for substantive
# backend/coding work unless explicitly allowed via small_fix or opt-in.
# Use exact family names to avoid false positives (e.g. "mini" matching "gemini").
WEAK_MODEL_FAMILIES = frozenset({
    "north-mini", "qwen3-0.5b", "qwen3-1.7b", "qwen3-4b", "qwen3-7b",
    "qwen3.5-9b", "smollm", "phi-3", "phi-3.5", "gemma-2-2b", "gemma-2-9b",
    "llama-3.2-1b", "llama-3.2-3b", "qwen2.5-0.5b", "qwen2.5-1.5b",
    "qwen2.5-3b", "qwen2.5-7b", "stablelm", "tinyllama", "stable-code",
    "codegemma-2b", "codegemma-7b", "starcoder2-3b", "starcoder2-7b",
    "deepseek-coder-1.3b", "deepseek-coder-6.7b", "deepseek-coder-v2-lite",
    "allam", "allam-2-7b", "allam-7b",
})

# Kinds that require capable models (not weak/small models).
CAPABILITY_FLOOR_KINDS = frozenset({
    "backend_agentic", "frontend_ui", "reasoning_planning", "long_context", "tests_ci",
})


# Models declaring fewer than this many billions of parameters are weak for
# substantive work. The weak family list tops out at 9b; strong local models
# such as the 35B Qwen4 stay above this line.
WEAK_MAX_PARAMS_B = 10.0

# Standalone parameter-size tokens such as "7b", "0.5b", or "35b". The
# lookarounds keep the match inside one token: "a3b" in "qwen4-35b-a3b" is
# skipped (a letter precedes the digits) and "llama-3-70b" reads as 70, not
# the 3.7 the old hyphen-spanning regex produced.
_PARAM_SIZE_RE = re.compile(r"(?<![a-z0-9])(\d+(?:\.\d+)?)b(?![a-z0-9])", re.IGNORECASE)


def declared_params_b(name: str) -> float | None:
    """Extract a declared parameter count (in billions) from a model name.

    Returns the last standalone "Nb" token found (totals are usually written
    last), or None when the name declares no parameter size.
    """
    matches = _PARAM_SIZE_RE.findall(name)
    if not matches:
        return None
    try:
        return float(matches[-1])
    except ValueError:
        return None


def _is_weak_family_name(name: str) -> bool:
    """True when name is, or is prefixed by, a known weak family.

    Exact-or-prefix matching avoids substring false positives such as "mini"
    inside "gemini", while still catching variants like "qwen3-4b-instruct".
    """
    for weak in WEAK_MODEL_FAMILIES:
        if name == weak or name.startswith(weak + "-") or name.startswith(weak + "."):
            return True
    return False


def is_weak_model(route: dict[str, Any]) -> bool:
    """Check if a route uses a weak/small model.

    A model is weak when its family (or the last segment of its native id)
    is a known weak family, or when it declares fewer than
    WEAK_MAX_PARAMS_B parameters in its name. This catches tiny models such
    as "groq/allam-2-7b" even when the family key is missing or generic.
    """
    family = family_of_route(route).lower()
    if _is_weak_family_name(family):
        return True
    native = str(route.get("native_id") or "").lower()
    if _is_weak_family_name(native.rsplit("/", 1)[-1]):
        return True
    params_b = declared_params_b(native)
    return params_b is not None and params_b < WEAK_MAX_PARAMS_B


def is_local_route(route: dict[str, Any]) -> bool:
    """Check if a route is a local model."""
    return str(route.get("privacy_class") or "") == "local"


def meets_capability_floor(
    route: dict[str, Any],
    scores: dict[str, Score],
    kind: str,
    *,
    small_fix: bool = False,
    privacy: str = "dev",
) -> bool:
    """Determine if a route meets the capability floor for a given kind.

    A model is capable if it has:
    - An established score >= 50, OR
    - A provisional score >= 60, OR
    - Is in the known strength order for this kind (strong family), OR
    - Is not a known weak model, has tool support, and either
      sufficient context (>= 32k) or a declared parameter count >= 10B.

    Known weak families are matched exactly or by family prefix (never as
    substrings) to avoid false positives like "mini" matching "gemini".
    Routes with an unknown context window (for example unprobed local routes)
    fall back to the declared parameter size as the capability signal.
    """
    if small_fix:
        return True

    # A declared size below the line is weak whatever its family is called: a
    # 4B member of a strong family is still a 4B model.
    declared = declared_params_b(str(route.get("native_id") or ""))
    if declared is not None and declared < WEAK_MAX_PARAMS_B:
        return False

    model_id = str(route.get("model_id") or "")
    score = scores.get(model_id)

    # Check scored capability
    if score is not None:
        if score.status == "established" and score.score >= 50.0:
            return True
        if score.status == "provisional" and score.score >= 60.0:
            return True

    # Check if family is in known strength order for this kind (known strong family)
    family = family_of_route(route).lower()
    native = str(route.get("native_id") or "").lower()
    strength_order = STRENGTH_ORDER.get(kind, ())
    for pattern in strength_order:
        if pattern in family or pattern in native:
            return True

    # Reject known weak/small models (exact family match or declared size).
    if is_weak_model(route):
        return False

    # Substantive work requires tool support.
    if not route.get("tool_support", 1):
        return False

    # Context window: when known, require at least 32k.
    context = route.get("context_tokens")
    if context is not None:
        return int(context) >= 32768

    # Context unknown: fall back to the declared parameter size.
    params_b = declared_params_b(native)
    return params_b is not None and params_b >= WEAK_MAX_PARAMS_B


PAID_DISPOSITIONS = (
    "not_requested",
    "paid_first_forbidden",
    "paid_approval_required",
    "allowed",
)

# Paid-approval kinds that bind to a job, route, cost ceiling, and expiry.
#: A model that worked on this many different jobs in the window and finished
#: none gets no more substantive work until those tries have aged out.
HOPELESS_MIN_JOBS = 4
HOPELESS_WINDOW_DAYS = 7
#: The same rest for a model whose work was reviewed this often and never passed once.
HOPELESS_MIN_REVIEWS = 8

APPROVAL_KINDS = ("paid_dispatch", "push", "merge", "deploy")


@dataclass
class Constraints:
    """Caller-authoritative request constraints."""

    kind: str = "auto"
    free_only: bool = True
    max_cost_microusd: int = 0
    privacy: str = "private"  # private means the local adapter only
    min_context: int | None = None
    needs_vision: bool = False
    requested_native_id: str | None = None
    small_fix: bool = False
    owner_scope: str = ""  # for example an agy job, which may never use Google One
    task_text: str = ""  # used only in memory, never written to a selection


@dataclass
class Excluded:
    route_id: str
    native_id: str
    provider: str
    reason: str
    detail: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "route_id": self.route_id,
            "native_id": self.native_id,
            "provider": self.provider,
            "reason": self.reason,
            "detail": self.detail,
        }


@dataclass
class FreeEvidence:
    """One eligible free route's terminal outcome, for the certificate."""

    route_id: str
    native_id: str
    provider: str
    probe_id: str = ""
    attempt_id: str = ""
    classification: str = "unknown"
    evidence_at: str = ""
    reset_at: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "route_id": self.route_id,
            "native_id": self.native_id,
            "provider": self.provider,
            "probe_id": self.probe_id,
            "attempt_id": self.attempt_id,
            "classification": self.classification,
            "evidence_at": self.evidence_at,
            "reset_at": self.reset_at,
        }


@dataclass
class FreeExhaustionCertificate:
    """Evidence that every eligible free route reached a terminal outcome."""

    job_id: str
    kind: str
    entries: list[FreeEvidence] = field(default_factory=list)
    created_at: str = ""
    max_age_s: int = 3600

    @property
    def complete(self) -> bool:
        """A stale log message or a successful process is not evidence."""
        terminal = {"ok", "quota_exhausted", "capacity_limited", "paid_only", "too_large",
                    "tool_incompatible", "safety_blocked", "unavailable", "rate_limited"}
        return bool(self.entries) and all(entry.classification in terminal for entry in self.entries)

    def is_current(self, now_epoch: float | None = None) -> bool:
        from datetime import datetime

        if not self.created_at:
            return False
        try:
            created = datetime.fromisoformat(self.created_at.replace("Z", "+00:00")).timestamp()
        except ValueError:
            return False
        now = now_epoch if now_epoch is not None else time.time()
        return (now - created) <= self.max_age_s

    def as_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "kind": self.kind,
            "entries": [entry.as_dict() for entry in self.entries],
            "created_at": self.created_at,
            "complete": self.complete,
            "current": self.is_current(),
        }


@dataclass
class Selection:
    """A ranked selection with reasons and never-hidden exclusions."""

    selection_id: str
    ranked: list[Candidate]
    excluded: list[Excluded]
    free_certificate: FreeExhaustionCertificate | None
    paid_disposition: str
    reasons: list[str] = field(default_factory=list)
    constraints: Constraints = field(default_factory=Constraints)

    def as_dict(self) -> dict[str, Any]:
        return {
            "selection_id": self.selection_id,
            "ranked": [candidate.as_dict() for candidate in self.ranked],
            "excluded": [item.as_dict() for item in self.excluded],
            "free_certificate": self.free_certificate.as_dict() if self.free_certificate else None,
            "paid_disposition": self.paid_disposition,
            "reasons": list(self.reasons),
            "constraints": {
                "kind": self.constraints.kind,
                "free_only": self.constraints.free_only,
                "max_cost_microusd": self.constraints.max_cost_microusd,
                "privacy": self.constraints.privacy,
                "min_context": self.constraints.min_context,
                "needs_vision": self.constraints.needs_vision,
            },
        }

    @property
    def top(self) -> Candidate | None:
        return self.ranked[0] if self.ranked else None


def is_kimi_on_cline(native_id: str, provider: str) -> bool:
    """Kimi on Cline is denied unconditionally, whatever a caller requests."""
    return provider == "cline_pass" and "kimi" in native_id.lower()


def is_denied(native_id: str, provider: str, owner_scope: str = "", quota_group: str = "") -> str | None:
    """Deny rules keyed by route and credential scope; returns a reason or None."""
    normalized = provider.replace("-", "_")
    if is_kimi_on_cline(native_id, normalized):
        return "kimi_on_cline_denied"
    if owner_scope == "agy" and normalized == "google":
        return "google_one_scope_forbidden"
    return None


def is_paid_last_resort(native_id: str, provider: str) -> int | None:
    """Index of a paid route in the ordered last-resort table, else None."""
    for index, (allowed_provider, allowed_native) in enumerate(PAID_LAST_RESORTS):
        if provider == allowed_provider and native_id == allowed_native:
            return index
    return None


def route_cost_microusd(route: dict[str, Any]) -> int | None:
    """Worst-case input cost for one bounded request, in micro-USD."""
    price = route.get("price_in_microusd")
    if price is None:
        native = str(route.get("native_id") or "")
        if native in PAID_LAST_RESORT_PRICES:
            price = PAID_LAST_RESORT_PRICES[native][0]
    return None if price is None else int(price)


def over_budget(route: dict[str, Any], max_cost_microusd: int) -> bool:
    """A price above the ceiling blocks; an unknown paid price blocks at zero."""
    cost = route_cost_microusd(route)
    if cost is None:
        # A free route with no recorded price sits inside any ceiling. A paid
        # route with an unknown price cannot be guessed into a zero budget.
        return not is_free_route(route) and max_cost_microusd <= 0
    return cost > max_cost_microusd


# Models that classify, embed or score text rather than answer: safety and
# guard classifiers, embedders, rerankers and reward models. One picked for a
# coding job (2026-12-11: nemotron-3.5-content-safety) only wastes an attempt.
# Also models built for one other task, all picked for coding jobs on
# 2026-12-12: image generators and editors (qwen-image, qwen-image-edit),
# translators (riva-translate, north-small-translate), image captioners
# (paligemma, aya-vision) and instrument calibration (ising-calibration).
# Tool pickers, summarizers and extractors: one that can only name the next tool,
# never write a word, had 103 turns at jobs by 2026-12-25, looped and left 2 commits.
# Chat models that also read images (the -vl ones) are not excluded.
NOT_A_CHAT_MODEL = re.compile(
    r"(content-safety|safety-guard|safeguard|guard-|-guard|embed|rerank|reward"
    r"|[-_/]image\b|image[-_]edit|image[-_][0-9]|translate|paligemma|aya-vision|calibration|deep-research|robotics"
    r"|[-/](?:toolcall|summarize|extract)\b)",
    re.IGNORECASE,
)


def is_chat_model(route: dict[str, Any]) -> bool:
    """A model that answers in writing.

    The name tells for most others; for the rest the provider's own card does:
    a song model (Lyria, 2026-12-25) reads and writes text too, so it looked like
    a free assistant, although every song costs money and every job sent to it failed.
    """
    if NOT_A_CHAT_MODEL.search(str(route.get("native_id") or "")):
        return False
    try:
        writes = ((json.loads(route.get("card_json") or "{}") or {}).get("architecture") or {}).get("output_modalities")
    except (AttributeError, TypeError, ValueError):
        return True
    return not (isinstance(writes, list) and {"audio", "image", "video"} & {str(kind).lower() for kind in writes})


def health_of(probe_states: dict[str, RouteProbeState], route_id: str) -> RouteProbeState:
    return probe_states.get(route_id, RouteProbeState(route_id=route_id))


def _costs_money(route: dict[str, Any], now: float) -> bool:
    """The last short question was answered with "only for money" or "add credit".

    A free model never asks for credit, so this one is not free, whatever a list says.
    That does not pass by itself like a used-up quota, so no job is spent on finding out: the
    availability loop asks again every quarter of an hour, and the model is back with the first
    good answer. Without a recent answer (the loop stood still) the model is tried as before.
    """
    if route.get("direct_probe_state") not in {"paid_only", "credit_error"}:
        return False
    asked_at = iso_to_epoch(route.get("direct_probe_at"))
    return asked_at is not None and now - asked_at <= 3 * MAX_COOLDOWN_S


def eligible_free_routes(
    routes: Sequence[dict[str, Any]],
    probe_states: dict[str, RouteProbeState],
    constraints: Constraints,
    *,
    purpose: str = "agent_job",
    now_epoch: float | None = None,
) -> tuple[list[dict[str, Any]], list[Excluded]]:
    """Hard filters, then a free/paid partition. Local routes are never off-box.

    ``purpose`` is ``agent_job`` (tool-call probe required) or ``chat`` (text
    probe enough). The tool-call gate keeps a text-only route admitted to chat
    while it is never scheduled for agent work.
    """
    eligible: list[dict[str, Any]] = []
    excluded: list[Excluded] = []
    for route in routes:
        native = str(route.get("native_id") or "")
        provider = str(route.get("provider_id") or route.get("provider") or "")
        route_id = str(route.get("id") or "")
        local = str(route.get("privacy_class") or "") == "local"

        deny = is_denied(native, provider, constraints.owner_scope, str(route.get("quota_group") or ""))
        if route.get("deny_reason"):
            deny = str(route["deny_reason"])
        if deny:
            excluded.append(Excluded(route_id, native, provider, "denied", deny))
            continue
        if route.get("tombstoned"):
            excluded.append(Excluded(route_id, native, provider, "tombstoned", "route disappeared from discovery"))
            continue
        if not is_chat_model(route):
            excluded.append(
                Excluded(route_id, native, provider, "not_a_chat_model", "made for another task (classifying, pictures, sound), not an assistant")
            )
            continue
        if not route.get("enabled", 1):
            excluded.append(Excluded(route_id, native, provider, "disabled", "route disabled"))
            continue
        if constraints.privacy == "private" and not local:
            excluded.append(Excluded(route_id, native, provider, "privacy_ineligible", "private means local only"))
            continue
        if constraints.needs_vision and not route.get("vision"):
            excluded.append(Excluded(route_id, native, provider, "non_vision", "vision required"))
            continue
        min_context = constraints.min_context
        if min_context:
            context = route.get("context_tokens")
            provenance = str(route.get("context_provenance") or "unknown")
            if context is None or provenance == "unknown":
                excluded.append(
                    Excluded(route_id, native, provider, "insufficient_context", "context unknown is never unlimited")
                )
                continue
            if int(context) < int(min_context):
                excluded.append(
                    Excluded(route_id, native, provider, "insufficient_context", f"{context} < {min_context}")
                )
                continue
        if not is_free_route(route) and over_budget(route, constraints.max_cost_microusd):
            excluded.append(Excluded(route_id, native, provider, "over_budget", "above max cost"))
            continue
        if not is_free_route(route) and constraints.free_only:
            excluded.append(Excluded(route_id, native, provider, "paid_not_approved", "free_only without approval"))
            continue
        if not is_free_route(route) and is_paid_last_resort(native, provider) is None:
            excluded.append(
                Excluded(route_id, native, provider, "paid_not_approved", "not an allowed paid last resort")
            )
            continue
        if purpose == "agent_job":
            max_tokens = route.get("max_request_tokens")
            if max_tokens is not None and int(max_tokens) < MIN_AGENT_JOB_REQUEST_TOKENS:
                excluded.append(
                    Excluded(
                        route_id,
                        native,
                        provider,
                        "max_request_too_small",
                        f"max_request_tokens={max_tokens}: short structured calls only, not agent jobs",
                    )
                )
                continue
        state = health_of(probe_states, route_id)
        required_tier = "tool_call" if purpose == "agent_job" else "text"
        tier_state = state.tool_state if required_tier == "tool_call" else state.text_state
        if tier_state == "tool_incompatible":
            excluded.append(
                Excluded(route_id, native, provider, "tool_incompatible", "text ok, tool-call payload rejected")
            )
            continue
        if _costs_money(route, time.time() if now_epoch is None else now_epoch):
            excluded.append(Excluded(route_id, native, provider, "not_healthy", "paid_only"))
            continue
        checked_at = state.tool_at if required_tier == "tool_call" else state.text_at
        if tier_state in {"quota_exhausted", "capacity_limited", "paid_only", "unavailable"} and (
            checked_at is None
            or (time.time() if now_epoch is None else now_epoch) - checked_at > MAX_COOLDOWN_S
            or (state.text_state == "ok" and (state.text_at or 0.0) > checked_at)
        ):
            tier_state = "unknown"  # Old news: such a refusal passes, so the model is tried again.
        if tier_state in {"quota_exhausted", "capacity_limited", "paid_only", "safety_blocked", "too_large", "unavailable"}:
            excluded.append(Excluded(route_id, native, provider, "not_healthy", tier_state))
            continue
        eligible.append(route)
    return eligible, excluded


def paid_disposition(
    constraints: Constraints,
    certificate: FreeExhaustionCertificate | None,
    *,
    failed_free_attempts: int,
    approvals: Sequence[dict[str, Any]] | None = None,
    now_epoch: float | None = None,
    route: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Decide whether a paid attempt may be considered at all.

    A queue never escalates to paid by itself, and a paid model is never the
    job's first model.
    """
    if constraints.free_only:
        return "not_requested", "free_only constraint"
    if failed_free_attempts < 1:
        return "paid_first_forbidden", "a paid model is never the job's first model"
    if certificate is None or not certificate.complete or not certificate.is_current(now_epoch):
        return "paid_approval_required", "free exhaustion certificate is missing, incomplete, or stale"
    if route is not None:
        native = str(route.get("native_id") or "")
        provider = str(route.get("provider_id") or route.get("provider") or "")
        if is_paid_last_resort(native, provider) is None:
            return "paid_approval_required", "not an allowed paid last resort"
    approvals = approvals or []
    now = now_epoch if now_epoch is not None else time.time()

    for approval in approvals:
        if approval.get("kind") != "paid_dispatch" or approval.get("used_at"):
            continue
        expires = approval.get("expires_at")
        if expires:
            try:
                if datetime.fromisoformat(str(expires).replace("Z", "+00:00")).timestamp() < now:
                    continue
            except ValueError:
                continue
        if route is not None and approval.get("route_id") not in (None, route.get("id")):
            continue
        return "allowed", f"approval {approval.get('id')}"
    return "paid_approval_required", "no live approval bound to this job and route"


def build_certificate(
    store: Store,
    job_id: str,
    kind: str,
    free_routes: Sequence[dict[str, Any]],
    probe_states: dict[str, RouteProbeState],
    *,
    attempt_evidence: dict[str, str] | None = None,
    now: str | None = None,
) -> FreeExhaustionCertificate:
    """A free exhaustion certificate listing every eligible free route."""
    evidence = attempt_evidence or {}
    entries: list[FreeEvidence] = []
    for route in free_routes:
        route_id = str(route.get("id") or "")
        state = probe_states.get(route_id, RouteProbeState(route_id=route_id))
        classification = state.tool_state if state.tool_state != "unknown" else state.text_state
        if route_id in evidence:
            classification = evidence[route_id]
        entries.append(
            FreeEvidence(
                route_id=route_id,
                native_id=str(route.get("native_id") or ""),
                provider=str(route.get("provider_id") or route.get("provider") or ""),
                classification=classification,
                evidence_at=now or utc_now_iso(),
                reset_at=None,
            )
        )
    return FreeExhaustionCertificate(job_id=job_id, kind=kind, entries=entries, created_at=now or utc_now_iso())


def route_vision_caveat(route: dict[str, Any]) -> str | None:
    """The provider's graphics and image caveat for a route, if any.

    A local route is never caveated: a local GPU vision model is not a
    hosted attachment path, so local vision keeps its rank.
    """
    if str(route.get("privacy_class") or "") == "local":
        return None
    provider = str(route.get("provider_id") or route.get("provider") or "")
    return provider_vision_caveat(provider)


def demote_caveated_vision(
    candidates: Sequence[Candidate],
    constraints: Constraints,
) -> tuple[list[Candidate], list[str]]:
    """Rank caveated vision routes behind clean vision routes of the same tier.

    A provider caveat describes how a hosted provider handles an attachment,
    never how strong a model is, so it changes no capability score. It only
    reorders vision routes inside a tier: a caveated route stays eligible
    as a fallback, and a text-only route is never promoted above it. Free
    routes still rank above paid routes.
    """
    if not (constraints.needs_vision or constraints.kind == "vision_research"):
        return list(candidates), []
    ordered = list(candidates)
    notes: list[str] = []
    for tier in ("free", "paid"):
        indexes = [
            index
            for index, candidate in enumerate(ordered)
            if candidate.tier == tier and candidate.route.get("vision")
        ]
        if not indexes:
            continue
        clean: list[Candidate] = []
        caveated: list[Candidate] = []
        for candidate in (ordered[index] for index in indexes):
            caveat = route_vision_caveat(candidate.route)
            if caveat:
                candidate.reasons.append(f"provider graphics/image caveat: {caveat}")
                caveated.append(candidate)
            else:
                clean.append(candidate)
        if not caveated:
            continue
        for position, candidate in zip(indexes, clean + caveated, strict=True):
            ordered[position] = candidate
        for candidate in caveated:
            provider = str(candidate.route.get("provider_id") or candidate.route.get("provider") or "")
            native = str(candidate.route.get("native_id") or "")
            if clean:
                notes.append(f"vision route {native} demoted behind clean vision routes: {provider} caveat")
            else:
                notes.append(f"vision route {native} kept as fallback with caveat: {provider} caveat")
    return ordered, notes


def select(
    store: Store,
    constraints: Constraints,
    routes: Sequence[dict[str, Any]],
    probe_states: dict[str, RouteProbeState],
    scores: dict[str, Score],
    *,
    purpose: str = "agent_job",
    probe_latencies: dict[str, int] | None = None,
    certificate: FreeExhaustionCertificate | None = None,
    failed_free_attempts: int = 0,
    approvals: Sequence[dict[str, Any]] | None = None,
    now_epoch: float | None = None,
    free_routes_for_certificate: Sequence[dict[str, Any]] | None = None,
    attempt_evidence: dict[str, str] | None = None,
) -> Selection:
    """Deterministic selection for a fixed catalog, policy, and request."""
    if constraints.kind not in ("auto", *KINDS):
        raise ValueError(f"unknown kind: {constraints.kind}")
    if constraints.kind == "auto" and not constraints.task_text:
        raise ValueError("kind auto without task text is an error")
    if constraints.privacy not in ("private", "dev"):
        raise ValueError(f"unknown privacy: {constraints.privacy}")

    eligible, excluded = eligible_free_routes(routes, probe_states, constraints, purpose=purpose, now_epoch=now_epoch)

    # Capability floor: for substantive kinds, exclude weak/small/local models
    # unless small_fix is set. An explicitly requested model is allowed for the
    # initial attempt, but fallback routes must still satisfy the floor.
    # Local routes for private privacy must also meet the capability floor
    # for substantive kinds (no silent bypass for weak local models).
    kind_for_floor = constraints.kind if constraints.kind != "auto" else "backend_agentic"
    last_choice: dict[str, str] = {}
    if kind_for_floor in CAPABILITY_FLOOR_KINDS and not constraints.small_fix:
        floor_eligible: list[dict[str, Any]] = []
        requested = constraints.requested_native_id
        for route in eligible:
            native_id = str(route.get("native_id") or "")
            is_requested = bool(requested and native_id == requested)
            is_local = is_local_route(route)
            if is_requested:
                # Allow the explicitly requested model for the first attempt
                floor_eligible.append(route)
            elif is_local:
                # Local routes must meet capability floor for substantive kinds,
                # even with privacy=private. Only small_fix bypasses the floor.
                if meets_capability_floor(route, scores, kind_for_floor, small_fix=constraints.small_fix, privacy=constraints.privacy):
                    floor_eligible.append(route)
                else:
                    excluded.append(Excluded(
                        str(route.get("id") or ""),
                        str(route.get("native_id") or ""),
                        str(route.get("provider_id") or route.get("provider") or ""),
                        "below_capability_floor",
                        f"{kind_for_floor} requires a capable model; local models need small_fix or explicit opt-in",
                    ))
            elif not meets_capability_floor(route, scores, kind_for_floor, small_fix=constraints.small_fix, privacy=constraints.privacy):
                excluded.append(Excluded(
                    str(route.get("id") or ""),
                    str(route.get("native_id") or ""),
                    str(route.get("provider_id") or route.get("provider") or ""),
                    "below_capability_floor",
                    f"{kind_for_floor} requires a capable model; weak/small/local models need small_fix or explicit opt-in",
                ))
            else:
                floor_eligible.append(route)
        # Judged by its record too, not only by its name (Dec 2026: one free
        # model was started on dozens of jobs and never finished a single one).
        recent = job_track_record(store, now_epoch=now_epoch, window_days=HOPELESS_WINDOW_DAYS)

        def hopeless(route: dict[str, Any]) -> str:
            """Why this model gets no more substantive work for now; empty when it does."""
            native = str(route.get("native_id") or "")
            record = recent.get(track_key(native))
            if native == requested or record is None:
                return ""
            if record.jobs >= HOPELESS_MIN_JOBS and record.finished == 0:
                return f"finished none of its jobs in the last {HOPELESS_WINDOW_DAYS} days"
            if record.judged >= HOPELESS_MIN_REVIEWS and record.passed == 0:
                return f"none of its {record.judged} reviewed results passed in the last {HOPELESS_WINDOW_DAYS} days"
            return ""

        # Such a model goes to the end of the line, not off it: it is asked only when no
        # better one can run the job now, so that the job never waits for one.
        last_choice = {str(route.get("id")): hopeless(route) for route in floor_eligible if hopeless(route)}
        eligible = floor_eligible

    # A route that keeps taking real jobs of this kind and handing in nothing
    # also goes to the end of the line for that kind (Dec 2026: one free model
    # burned its turns again and again while the provider answered fine). The
    # tally says "unknown" with too few tries, and one success moves the route
    # back up at once, so it is never shut out of the roster. Its reason is the
    # specific per-kind one: it counts tries, so it replaces the vaguer one.
    nowork = no_work_record(store, now_epoch=now_epoch, window_days=NOWORK_WINDOW_DAYS)
    for route in eligible:
        record = nowork.get((str(route.get("id")), kind_for_floor))
        if record is None:
            continue
        if record.last_ok or record.rate == "unknown":
            continue
        if isinstance(record.rate, float) and record.rate >= NOWORK_MOSTLY_RATE:
            last_choice[str(route.get("id"))] = (
                f"hands in no work: {record.no_work} of {record.tries} tries in the last {NOWORK_WINDOW_DAYS} days"
            )

    # A route that keeps repeating tool calls until Curator stops it also goes
    # to the end of the line (Dec 2026: free routes looped dozens of times
    # while barely finishing jobs). Too few tries stay unknown, and consecutive
    # clean finishes move the route back up automatically.
    loops = loop_record(store, now_epoch=now_epoch, window_days=LOOP_WINDOW_DAYS)
    requested_native = constraints.requested_native_id
    for route in eligible:
        route_id = str(route.get("id"))
        if route_id in last_choice or str(route.get("native_id") or "") == requested_native:
            continue
        lrec = loops.get(route_id)
        if lrec is not None and lrec.demoted:
            last_choice[route_id] = (
                f"keeps looping: {lrec.loops} of {lrec.tries} tries in the last {LOOP_WINDOW_DAYS} days"
            )

    # If no eligible routes remain after capability floor, fail early with clear reason.
    if not eligible:
        reasons = [f"no eligible route meets capability floor for {kind_for_floor}"]
        selection_id = new_id("sel")
        stamp = utc_now_iso()
        ranked_json, excluded_json = compact_selection_row([], [item.as_dict() for item in excluded])
        store.execute(
            "INSERT INTO selections (id, request_metadata_json, policy_version, scoring_version, ranked_json,"
            " excluded_json, free_certificate_id, created_at, shrunk_at) VALUES (?,?,?,?,?,?,?,?,?)",
            (
                selection_id,
                json.dumps(
                    {
                        "kind": constraints.kind,
                        "small_fix": constraints.small_fix,
                        "privacy": constraints.privacy,
                        "min_context": constraints.min_context,
                        "needs_vision": constraints.needs_vision,
                        "free_only": constraints.free_only,
                        "owner_scope": constraints.owner_scope,
                    },
                    sort_keys=True,
                ),
                POLICY_VERSION,
                SCORING_VERSION,
                ranked_json,
                excluded_json,
                None,
                stamp,
                stamp,
            ),
        )
        return Selection(
            selection_id=selection_id,
            ranked=[],
            excluded=excluded,
            free_certificate=None,
            paid_disposition="not_requested",
            reasons=reasons,
            constraints=constraints,
        )

    # LOCAL_LAST: local GPU models are only used when all remote free routes
    # are truly exhausted (quota, outage), not just at capacity or cooling down,
    # or when our own finished jobs show that the local one is faster.
    # Controlled by CURATOR_LOCAL_LAST=1 (default). Quick vision questions are the exception.
    import os
    local_last = os.environ.get("CURATOR_LOCAL_LAST", "1").strip().lower() not in {"0", "false", "no"}
    ranked = rank_candidates(
        eligible,
        scores,
        proven={route_id for route_id, state in probe_states.items() if state.tool_state == "ok"},
        kind=constraints.kind if constraints.kind != "auto" else "backend_agentic",
        small_fix=constraints.small_fix,
        probe_latencies=probe_latencies,
        paid_allowed=not constraints.free_only,
        track=job_track_record(store, now_epoch=now_epoch),
        loops=loops,
        local_last=local_last,
        needs_vision=constraints.needs_vision,
    )
    ranked, caveat_notes = demote_caveated_vision(ranked, constraints)
    late = [c for c in ranked if c.tier == "free" and str(c.route.get("id")) in last_choice and not is_local_route(c.route)]
    if late:
        ranked = [candidate for candidate in ranked if candidate not in late]
        # Behind every other free online model; a local one still comes last.
        place = max((i + 1 for i, c in enumerate(ranked) if c.tier == "free" and not is_local_route(c.route)), default=0)
        ranked[place:place] = late
    free_ranked = [candidate for candidate in ranked if candidate.tier == "free"]
    paid_ranked = [candidate for candidate in ranked if candidate.tier == "paid"]

    requested = constraints.requested_native_id
    reasons: list[str] = list(caveat_notes)
    reasons += [f"{c.route.get('native_id')} asked last: {last_choice[str(c.route.get('id'))]}" for c in late]
    if requested:
        # A caller may request a native model, but a paid first model and the
        # Cline Kimi ban still bite.
        match = [candidate for candidate in ranked if candidate.route.get("native_id") == requested]
        if not match:
            denial = next((item for item in excluded if item.native_id == requested), None)
            if denial is not None:
                reasons.append(f"requested {requested} excluded: {denial.reason} ({denial.detail})")
            else:
                reasons.append(f"requested {requested} is not in the eligible catalog")
        else:
            ordered = match + [candidate for candidate in free_ranked if candidate.route.get("native_id") != requested]
            ordered += [candidate for candidate in paid_ranked if candidate.route.get("native_id") != requested]
            ranked = ordered
            reasons.append(f"requested {requested} placed first")

    if certificate is None and free_routes_for_certificate is not None:
        certificate = build_certificate(
            store,
            job_id="pending",
            kind=constraints.kind,
            free_routes=free_routes_for_certificate,
            probe_states=probe_states,
            attempt_evidence=attempt_evidence,
        )

    disposition, detail = "not_requested", "free_only constraint"
    if not constraints.free_only and paid_ranked:
        # The allowed paid last resorts are tried in the fixed table order,
        # never in strength order: OpenRouter DeepSeek, then Cline DeepSeek.
        ordered_paid = sorted(
            paid_ranked,
            key=lambda candidate: is_paid_last_resort(
                str(candidate.route.get("native_id") or ""),
                str(candidate.route.get("provider_id") or candidate.route.get("provider") or ""),
            )
            if is_paid_last_resort(
                str(candidate.route.get("native_id") or ""),
                str(candidate.route.get("provider_id") or candidate.route.get("provider") or ""),
            )
            is not None
            else 99,
        )
        top_paid = ordered_paid[0]
        disposition, detail = paid_disposition(
            constraints,
            certificate,
            failed_free_attempts=failed_free_attempts,
            approvals=approvals,
            now_epoch=now_epoch,
            route=top_paid.route,
        )
        if disposition == "allowed":
            ranked = [*free_ranked, top_paid]
        reasons.append(f"paid disposition {disposition}: {detail}")
        if disposition != "allowed":
            # A requested paid route without a live disposition never jumps
            # ahead of a healthy free model.
            paid_requests = [
                candidate
                for candidate in ranked
                if candidate.tier == "paid" and (not requested or candidate.route.get("native_id") == requested)
            ]
            for candidate in paid_requests:
                ranked = [item for item in ranked if item is not candidate]
                excluded.append(
                    Excluded(
                        str(candidate.route.get("id") or ""),
                        str(candidate.route.get("native_id") or ""),
                        str(candidate.route.get("provider_id") or candidate.route.get("provider") or ""),
                        "paid_not_approved",
                        detail,
                    )
                )

    selection_id = new_id("sel")
    stamp = utc_now_iso()
    ranked_json, excluded_json = compact_selection_row(
        [candidate.as_dict() for candidate in ranked], [item.as_dict() for item in excluded]
    )
    store.execute(
        "INSERT INTO selections (id, request_metadata_json, policy_version, scoring_version, ranked_json,"
        " excluded_json, free_certificate_id, created_at, shrunk_at) VALUES (?,?,?,?,?,?,?,?,?)",
        (
            selection_id,
            json.dumps(
                {
                    "kind": constraints.kind,
                    "small_fix": constraints.small_fix,
                    "privacy": constraints.privacy,
                    "min_context": constraints.min_context,
                    "needs_vision": constraints.needs_vision,
                    "free_only": constraints.free_only,
                    "owner_scope": constraints.owner_scope,
                },
                sort_keys=True,
            ),
            POLICY_VERSION,
            SCORING_VERSION,
            ranked_json,
            excluded_json,
            certificate.job_id if certificate else None,
            stamp,
            stamp,
        ),
    )
    reasons.append(f"{len(eligible)} eligible, {len(excluded)} excluded")
    return Selection(
        selection_id=selection_id,
        ranked=ranked,
        excluded=excluded,
        free_certificate=certificate,
        paid_disposition=disposition,
        reasons=reasons,
        constraints=constraints,
    )


def store_paid_approval(
    store: Store,
    job_id: str,
    route_id: str | None,
    *,
    max_cost_microusd: int,
    expires_at: str,
    kind: str = "paid_dispatch",
) -> str:
    """Record a human approval bound to this job, route, cost, and expiry."""
    if kind not in APPROVAL_KINDS:
        raise ValueError(f"unknown approval kind: {kind}")
    approval_id = new_id("appr")
    store.execute(
        "INSERT INTO approvals (id, job_id, kind, bound_sha, route_id, max_cost_microusd, expires_at, used_at)"
        " VALUES (?,?,?,?,?,?,?,?)",
        (approval_id, job_id, kind, None, route_id, max_cost_microusd, expires_at, None),
    )
    return approval_id


def active_approvals(store: Store, job_id: str) -> list[dict[str, Any]]:
    rows = store.fetchall("SELECT * FROM approvals WHERE job_id=?", (job_id,))
    return rows


def bootstrap_scores(store: Store, routes: Sequence[dict[str, Any]], *, now_epoch: float | None = None) -> dict[str, Score]:
    """Seed the dated priors onto discovered models and compute one kind pass."""
    from .scoring import compute_scores

    index = catalog_family_index(store)
    seed_observations(store, index)
    scores: dict[str, Score] = {}
    for kind in ("frontend_ui", "backend_agentic", "tests_ci"):
        scores.update(compute_scores(store, kind=kind, now_epoch=now_epoch))
    return scores
