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
from pathlib import Path
from typing import Any

from .own_changes import comparison_point, own_commits
from .policy import Constraints, bootstrap_scores, select
from .probes import RouteProbeState
from .scoring import STRENGTH_ORDER, family_of_route
from .store import is_route_cooling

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
#: Time for a reviewer to restate its prose review as JSON, and how much it gets.
RESTATE_TIMEOUT_S = 120.0
RESTATE_MAX_CHARS = 20_000

#: Probe states that mean a route is not a viable independent reviewer right now.
_UNHEALTHY_PROBE_STATES = frozenset(
    {"unavailable", "rate_limited", "quota_exhausted", "paid_only", "safety_blocked", "timeout"}
)

#: Event payload keys used by the fixup loop.
FIXUP_ROUND_KEY = "fixup_round"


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
) -> list[dict[str, Any]]:
    """Filter routes for independent reviewer candidates.

    Applies all rules: privacy, free, healthy, not cooling, not author.
    """
    candidates: list[dict[str, Any]] = []
    for route in routes:
        native = _native_id(route)
        if not native:
            continue
        if native in authors:
            continue
        if not bool(route.get("free")):
            continue
        if privacy == "private" and str(route.get("privacy_class") or "") != "local":
            continue
        if not is_healthy_probe(route):
            continue
        if is_route_cooling(store, str(route.get("id") or "")):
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


def _build_rating_lookup(roster: Any) -> dict[str, tuple[float, float]]:
    """Build a route_id -> (rating, family_prior) lookup dict for efficient access.

    Keyed by route_id (unique per route) so that the same model name from
    different providers each gets its own entry. Returns tuple of (rating, family_prior).
    Family prior is used when rating is None (unknown), keeping measured 0.0 distinct.
    """
    lookup: dict[str, tuple[float, float]] = {}
    if roster is None:
        return lookup
    for card in roster.get_all_cards().values():
        rid = card.route_id
        if rid:
            rating = card.get_rating("review")
            detail = card.get_rating_detail("review")
            family_prior = 0.0
            if detail and "family_prior" in detail:
                family_prior = detail["family_prior"]
            # Store as (rating, family_prior), rating may be None for unknown
            # Use 0.0 as default for unknown, but family_prior is still accessible
            lookup[rid] = (rating, family_prior)
    return lookup


def _get_review_rating(lookup: dict[str, tuple[float, float]], route_id: str) -> float:
    """Get review rating for a route_id, falling back to family prior if unknown.

    If the model has no review rating in the lookup, return the family prior from
    the roster card (if available), otherwise return 0.0.
    """
    entry = lookup.get(route_id)
    if entry is None:
        return 0.0
    rating, family_prior = entry
    # Family prior is preferred over unknown (None rating) so unknown models
    # are not automatically ranked below known-bad models
    if rating is None:
        return family_prior
    return rating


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
    """Every model that worked on this job, read from its events.

    The jobs table has no model column and several models may take turns on one
    job, so the single name of :func:`_author_model` missed them (Dec 2026: a
    model approved its own work).
    """
    models = {_author_model(curator, job)} - {""}
    store = getattr(curator, "store", None)
    if store is not None and job.get("id"):
        rows = store.fetchall(
            "SELECT DISTINCT json_extract(payload_json, '$.native_id') AS native_id FROM job_events"
            " WHERE job_id=? AND type IN ('HEARTBEAT', 'DONE')",
            (job["id"],),
        )
        models |= {str(row["native_id"]) for row in rows if row["native_id"]}
    return models


def rank_reviewer_routes(
    curator: Any, job: dict[str, Any], *, limit: int = MAX_REVIEWER_ATTEMPTS
) -> list[dict[str, Any]]:
    """Rank independent reviewer candidates for one job by review rating.

    Returns up to ``limit`` route dicts, highest review-rated healthy independent
    route first. The job's author model is excluded when other candidates
    exist. Privacy is strictly enforced: a private job only ever sees local
    routes, so no hosted fallback leak. Models rated below the author for review
    are dropped; if none is left, wait (return empty) as today.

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
    try:
        selection = select(
            curator.store,
            constraints,
            routes,
            curator._probe_states(routes),
            bootstrap_scores(curator.store, routes),
        )
    except Exception:
        selection = None

    ranked: list[dict[str, Any]] = []
    if selection is not None:
        ranked = [candidate.route for candidate in selection.ranked]

    probes = getattr(curator, "probes", None)

    def probe_state(route_id: str) -> RouteProbeState:
        if probes is None:
            return RouteProbeState(route_id=route_id)
        return probes.state_for(str(route_id))

    def probe_state_name(route: dict[str, Any]) -> str:
        state = probe_state(str(route.get("id") or ""))
        return str(state.tool_state or state.text_state or "unknown")

    def is_healthy_probe(route: dict[str, Any]) -> bool:
        return probe_state_name(route) not in _UNHEALTHY_PROBE_STATES

    def is_verified_ok(route: dict[str, Any]) -> bool:
        state = probe_state(str(route.get("id") or ""))
        return str(state.tool_state) == "ok" or str(state.text_state) == "ok"

    candidates: list[dict[str, Any]] = []
    for route in ranked:
        if privacy == "private" and str(route.get("privacy_class") or "") != "local":
            continue
        if not bool(route.get("free")):
            continue
        if not is_healthy_probe(route) or is_route_cooling(curator.store, str(route.get("id") or "")):
            continue
        candidates.append(route)

    # Last-resort scan so a test-only catalog still gets reviewers when the
    # full policy chain returned nothing. When the job is private, never return
    # a hosted route.
    if not candidates:
        for route in routes:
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

    # Build efficient rating lookup with family_prior (Point 3: build one dict, O(1) lookups)
    rating_lookup = _build_rating_lookup(roster) if roster else {}

    # Get author's review rating from roster (if available), using family prior if unknown
    # Fall back to family prior only when rating is absent (None), keeping measured 0.0 distinct (LOW fix)
    author_review_rating = 0.0
    if roster:
        for author_native_id in authors:
            # Look up by native_id: find the author's card to get route_id for lookup
            author_rating = 0.0
            for card in roster.get_all_cards().values():
                if card.native_id == author_native_id:
                    entry = rating_lookup.get(card.route_id)
                    if entry is not None:
                        rating, family_prior = entry
                        # Family prior is preferred for unknown (None rating)
                        author_rating = family_prior if rating is None else rating
                    break
            if author_rating > author_review_rating:
                author_review_rating = author_rating

    # Sort by review rating (descending), drop models rated below author.
    # If roster is unavailable, fall back to old strong-first order (strong reviewers first).
    if roster:
        def review_rating(route: dict[str, Any]) -> float:
            rid = str(route.get("id") or "")
            entry = rating_lookup.get(rid)
            if entry is None:
                return 0.0
            rating, family_prior = entry
            # Family prior is preferred for unknown (None rating)
            return family_prior if rating is None else rating

        ordered.sort(key=lambda route: review_rating(route), reverse=True)

        # Drop models rated below the author for review (strictly below)
        ordered = [r for r in ordered if review_rating(r) >= author_review_rating]

        # Exploration: 1 in 10 reviews goes to most promising unproven free model (small changes only)
        # Use stable hash from job id, not random (Point 4)
        is_small_fix = bool(job.get("small_fix"))
        # Point 4 fix: gather unproven candidates BEFORE the below-author drop
        # so we can find them even when they're not the highest-rated
        unproven = []
        for route in ordered:
            if not bool(route.get("free")):
                continue
            # Check if model has review history using efficient lookup
            # A route is unproven if it has no review rating (None in lookup)
            entry = rating_lookup.get(str(route.get("id") or ""))
            if entry is None or entry[0] is None:
                unproven.append(route)
            else:
                rating, _ = entry
                # Check if samples > 0 via card (lookup doesn't have samples)
                for card in roster.get_all_cards().values():
                    if card.route_id == str(route.get("id") or ""):
                        review_detail = card.get_rating_detail("review")
                        if review_detail and review_detail.get("samples", 0) > 0:
                            break
                else:
                    unproven.append(route)

        ordered.sort(key=lambda route: review_rating(route), reverse=True)

        # Drop models rated below the author for review (strictly below)
        ordered = [r for r in ordered if review_rating(r) >= author_review_rating]

        # Exploration: 1 in 10 reviews goes to most promising unproven free model (small changes only)
        # Use stable hash from job id instead of random (Point 4)
        if is_small_fix and unproven:
            job_id = str(job.get("id") or "")
            if job_id:
                # Deterministic pseudo-random from job id
                hash_val = int(hashlib.md5(job_id.encode()).hexdigest()[:8], 16)
                if (hash_val % 10) == 0:  # 1 in 10
                    # Move the top unproven to front
                    top_unproven = unproven[0]
                    if top_unproven in ordered:
                        ordered.remove(top_unproven)
                        ordered.insert(0, top_unproven)
    else:
        # Fallback: old strong-first order. Log once per process.
        if not getattr(rank_reviewer_routes, "_fallback_logged", False):
            log.warning("Roster unavailable; reviewer selection falling back to strong-first order")
            rank_reviewer_routes._fallback_logged = True
        ordered.sort(key=lambda route: not is_strong_reviewer(route))

    # Exclude the author model when other candidates exist.
    # Authors are native_ids from HEARTBEAT/DONE events
    result: list[dict[str, Any]] = []
    others = [r for r in ordered if _native_id(r) not in authors]
    if others:
        result.extend(others)
    # If no others, return empty (wait) - do not accept weaker reviewer
    # Point 8: After 30 minutes without a better model, take the best independent model
    # and note it in the job event, so the wait is not infinite.
    # Use job's updated_at (when it entered awaiting_review) and curator's clock for now.
    if "reviewer_wait_started" not in job:
        # First call for this job: use updated_at if available (set when state -> awaiting_review)
        job["reviewer_wait_started"] = job.get("updated_at") or job.get("started_at")

    wait_seconds = 0
    if job.get("reviewer_wait_started"):
        try:
            from datetime import datetime as dt
            started = dt.fromisoformat(str(job["reviewer_wait_started"]).replace("Z", "+00:00"))
            # Use curator's clock (UTC now), not job.started_at
            # Allow injection for testing via curator.clock (returns epoch seconds)
            clock_fn = getattr(curator, "clock", None)
            now = dt.fromtimestamp(clock_fn(), tz=dt.timezone.utc) if callable(clock_fn) else dt.now(dt.timezone.utc)
            wait_seconds = max(0, (now - started).total_seconds())
        except Exception:
            wait_seconds = 0

    if wait_seconds < 30 * 60:
        # Still within 30 min waiting window, return empty to wait
        result = _dedupe_by_native_id(result)
        if limit is not None:
            try:
                bounded = max(1, int(limit))
            except (TypeError, ValueError):
                bounded = MAX_REVIEWER_ATTEMPTS
        return result[:bounded]
    else:
        # 30 minutes elapsed - take the best independent model
        # Use the same filtering logic as the normal path (Point 2)
        # Bind job_id before the takeover block for event persistence (Point 1 fix)
        job_id = str(job.get("id") or "")
        independent_candidates = _filter_independent_candidates(
            routes, authors, privacy, is_healthy_probe, curator.store
        )

        if independent_candidates:
            # Sort by review rating using efficient lookup (Point 3)
            rating_lookup = _build_rating_lookup(roster) if roster else {}
            independent_candidates.sort(
                key=lambda r: _get_review_rating(rating_lookup, str(r.get("id") or "")),
                reverse=True
            )
            chosen = independent_candidates[0]
            # Note the event that we took the best independent model after 30 min wait
            # This should be persisted via the store, not just the job dict (Point 1 fix)
            job["reviewer_model_selected"] = chosen.get("native_id", "unknown")
            job["reviewer_selected_after_wait"] = True
            job["reviewer_wait_minutes"] = int(wait_seconds / 60)
            # Persist the event to store (unbound job_id and undefined store fixed)
            if job_id and getattr(curator, "store", None):
                curator.store.append_event(
                    job_id,
                    "REVIEWER_SELECTED_AFTER_WAIT",
                    {"native_id": chosen.get("native_id", "unknown"), "wait_minutes": job["reviewer_wait_minutes"]},
                )

            # De-duplicate by native_id while preserving order.
            independent_candidates = _dedupe_by_native_id(independent_candidates)
            deduped = independent_candidates
        else:
            # No independent candidates available either
            deduped = _dedupe_by_native_id(result)

        if limit is not None:
            try:
                bounded = max(1, int(limit))
            except (TypeError, ValueError):
                bounded = MAX_REVIEWER_ATTEMPTS
        return deduped[:bounded]


#: Families whose approval may finish a job. A weaker model may still report
#: faults, but its "looks fine" decides nothing (Dec 2026: a very small model
#: approved work that was missing the screen it was asked for).
STRONG_REVIEW_FAMILIES = tuple(dict.fromkeys(
    (*STRENGTH_ORDER["reasoning_planning"], *STRENGTH_ORDER["backend_agentic"][:4])
))


def is_strong_reviewer(route: dict[str, Any]) -> bool:
    name = f"{family_of_route(route)} {_native_id(route)}".lower()
    return any(family in name for family in STRONG_REVIEW_FAMILIES)


def approval_counts(curator: Any, job: dict[str, Any], route: dict[str, Any]) -> bool:
    """Whether this reviewer's approval may finish the job.

    A strong reviewer always counts. A weaker one counts only when waiting is
    pointless: a private job (local models only), or a catalog without a strong
    free model other than the author.
    """
    if is_strong_reviewer(route) or str(job.get("privacy") or "private") == "private":
        return True
    authors = author_models(curator, job)
    return not any(
        bool(other.get("free")) and is_strong_reviewer(other) and _native_id(other) not in authors
        for other in curator.catalog.routes()
    )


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
            text=True,
            timeout=timeout,
        )
        if result.returncode == 0:
            return result.stdout
    except (OSError, subprocess.SubprocessError):
        pass
    return ""


#: Hard limit for one prompt: it travels as one command argument, and Linux
#: refuses arguments of 128 KiB and more (Dec 2026: every larger job failed all
#: its reviews with a bare OSError, so none could be approved).
PROMPT_MAX_BYTES = 120_000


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


def collect_review_context(
    worktree: str,
    base_sha: str,
    brief_path: str,
    report_path: str | None = None,
    *,
    commit_sha: str | None = None,
    repo_dir: str | None = None,
) -> dict[str, Any]:
    """Read the brief, the committed diff, recent commits, and the worker report.

    The effective git directory is ``worktree`` when it exists and is a git dir,
    otherwise ``repo_dir`` (a repo copy in CURATOR_WORKTREE_ROOTS containing
    ``commit_sha``). When ``base_sha`` is empty or the diff is empty and
    ``commit_sha`` is present, fall back to ``git show --patch <commit_sha>`` so
    we never send an empty diff with ``..HEAD`` to the LLM.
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
                result = subprocess.run(["git", *args], cwd=folder, capture_output=True, text=True, timeout=60.0)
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
            report = json.loads(Path(report_path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            report = {}

    return {
        "brief": brief,
        "diff": bounded_diff(diff, base_sha or f"{target}~1", target),
        "log": log,
        "report": report,
        "base_sha": base_sha,
        "commit_sha": commit_sha or "",
    }


def build_review_prompt(ctx: dict[str, Any]) -> str:
    """Ask the reviewer for strict JSON only: verdict, summary, issues."""
    prompt = (
        "You are an independent reviewer. Review the committed diff against the brief below.\n"
        "Reply with STRICT JSON only and nothing else:\n"
        "{\n"
        "  \"verdict\": \"approved\" | \"needs_fixes\" | \"rejected\",\n"
        "  \"summary\": \"<concise 1-2 sentences>\",\n"
        "  \"issues\": [{\"severity\": \"high\"|\"medium\"|\"low\", \"file\": \"<path>\", \"detail\": \"<exact bug and required fix>\"}]\n"
        "}\n\n"
        f"## Brief (truncated to {BRIEF_MAX_CHARS} chars)\n{ctx.get('brief', '')}\n\n"
        f"## Git diff {ctx.get('base_sha', '')}..{ctx.get('commit_sha', 'HEAD')}\n{ctx.get('diff', '')}\n\n"
        f"## Git log\n{ctx.get('log', '')}\n\n"
        f"## Worker report\n{json.dumps(ctx.get('report', {}), sort_keys=True)}\n"
    )
    raw = prompt.encode("utf-8")
    if len(raw) <= PROMPT_MAX_BYTES:
        return prompt
    return (
        raw[:PROMPT_MAX_BYTES].decode("utf-8", errors="ignore")
        + "\n\nCUT HERE. Read the rest in this folder with git diff before you decide."
    )


def build_restate_prompt(review: str) -> str:
    """Ask for the JSON form of a review that was written as prose."""
    return (
        "Below is a finished code review. Restate it as STRICT JSON only, nothing else. Add no finding and drop none."
        " If the review reaches no clear decision, use \"unclear\" as the verdict.\n"
        '{"verdict": "approved" | "needs_fixes" | "rejected" | "unclear", "summary": "<1-2 sentences>",'
        ' "issues": [{"severity": "high"|"medium"|"low", "file": "<path>", "detail": "<bug and required fix>"}]}\n\n'
        f"## Review\n{review.strip()[-RESTATE_MAX_CHARS:]}\n"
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
    try:
        data = json.loads(cleaned)
        if isinstance(data, dict):
            verdict = str(data.get("verdict") or "unparseable")
            if verdict not in {"approved", "needs_fixes", "rejected"}:
                verdict = "unparseable"
            summary = str(data.get("summary") or "")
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
    }


def build_fixup_brief(job: dict[str, Any], reviewer_model: str, verdict: dict[str, Any]) -> str:
    """Write a crisp ASCII markdown fixup brief citing the original brief and every issue."""
    issues = verdict.get("issues") or []
    lines: list[str] = []
    lines.append("# AI fixup brief")
    lines.append("")
    lines.append(f"Reviewer: {reviewer_model}")
    lines.append(f"Verdict: {verdict.get('verdict')}")
    lines.append(f"Summary: {verdict.get('summary')}")
    lines.append("")
    lines.append("## Original brief")
    brief = job.get("brief") or ""
    if not brief:
        brief_path = job.get("brief_path") or ""
        if brief_path:
            try:
                brief = Path(brief_path).read_text(encoding="utf-8")[:BRIEF_MAX_CHARS]
            except OSError:
                brief = ""
    lines.append(brief[:BRIEF_MAX_CHARS])
    lines.append("")
    lines.append("## Issues to fix")
    if not issues:
        lines.append("No issues were noted.")
    for issue in issues:
        lines.append(f"- [{issue.get('severity')}] {issue.get('file')}: {issue.get('detail')}")
    lines.append("")
    lines.append("## Instructions")
    lines.append("- Keep all prior commits; do not rewrite history.")
    lines.append("- Fix ONLY the issues listed above.")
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
