"""Independent AI reviewer and bounded auto-fixup for curator jobs.

A finished job lands in ``awaiting_review``. The reviewer picks a *different*
high-rated healthy route than the worker (an independent second opinion), reads
the brief plus the committed diff, asks for a strict JSON verdict, and - when
issues are found and auto-fixup is enabled - writes a crisp fixup brief and
queues a fixup run back onto the priority queue. Up to ``MAX_AI_FIXUP_ROUNDS``
(2) fixup rounds are attempted before the job is left in ``awaiting_review``
for human inspection.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from .policy import Constraints, bootstrap_scores, select

#: At most this many AI fixup rounds are queued for one job before escalating
#: to human review. Keeps the automatic fixup loop bounded.
MAX_AI_FIXUP_ROUNDS = 2

#: The review brief and diff are truncated to these sizes so one job cannot
#: starve the context window of the reviewer route.
BRIEF_MAX_CHARS = 6000
DIFF_MAX_CHARS = 24000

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


def select_reviewer_route(curator: Any, job: dict[str, Any]) -> dict[str, Any] | None:
    """Pick the highest-rated healthy route different from the worker model.

    Uses ``policy.select`` with ``kind='reasoning_planning'``,
    ``privacy=job['privacy']`` and ``free_only=True`` so the reviewer is an
    independent second opinion (never the same route that ran the job). Falls
    back to the single healthy route when it is the only one available.
    Returns ``None`` when no healthy route exists right now.

    ``policy.select`` already returns ``selection.ranked`` sorted
    highest-rated-healthy first, so that order is preserved: the first healthy
    route that is not the author model wins. ``rating`` is only used as a
    fallback ordering when ``policy.select`` returned nothing.
    """
    model = _author_model(curator, job)
    privacy = str(job.get("privacy") or "private")

    constraints = Constraints(
        kind="reasoning_planning",
        free_only=True,
        privacy=privacy,
    )
    routes = curator.catalog.routes()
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

    candidates: list[dict[str, Any]] = []
    if selection is not None:
        for candidate in selection.ranked:
            route = candidate.route
            if _healthy(route):
                candidates.append(route)
        # Preserve policy.select()'s ranking: highest-rated healthy first.
        # Pick the first healthy route that is not the author model.
        for route in candidates:
            if _native_id(route) != model:
                return route
        if candidates:
            # Every healthy ranked route is the author model: fall back to the
            # author route itself rather than returning None.
            return candidates[0]
        # No healthy ranked candidate: fall through to the last-resort scan.

    # Last-resort scan: every free, healthy route so a test-only catalog still
    # gets a reviewer when the full policy chain is not configured. When the
    # job is private, never return a hosted route.
    fallback: list[dict[str, Any]] = []
    for route in routes:
        if not bool(route.get("free")) or not _healthy(route):
            continue
        if privacy == "private" and str(route.get("privacy_class") or "") != "local":
            continue
        fallback.append(route)
    if not fallback:
        return None
    # Only use 'rating' as a fallback order when policy.select returned nothing.
    rated = [r for r in fallback if isinstance(r.get("rating"), (int, float))]
    unrated = [r for r in fallback if not isinstance(r.get("rating"), (int, float))]
    rated.sort(key=_rate, reverse=True)
    ordered = rated + unrated
    for route in ordered:
        if _native_id(route) != model:
            return route
    return ordered[0]


def collect_review_context(
    worktree: str,
    base_sha: str,
    brief_path: str,
    report_path: str | None = None,
) -> dict[str, Any]:
    """Read the brief, the committed diff, recent commits, and the worker report."""
    brief = ""
    try:
        brief = Path(brief_path).read_text(encoding="utf-8")[:BRIEF_MAX_CHARS]
    except OSError:
        brief = ""

    diff = ""
    try:
        result = subprocess.run(
            ["git", "diff", base_sha, "HEAD"],
            cwd=worktree,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if result.returncode == 0:
            diff = result.stdout[:DIFF_MAX_CHARS]
    except (OSError, subprocess.SubprocessError):
        diff = ""

    log = ""
    try:
        result = subprocess.run(
            ["git", "log", "--oneline", f"{base_sha}..HEAD"],
            cwd=worktree,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if result.returncode == 0:
            log = result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        log = ""

    report: dict[str, Any] = {}
    if report_path:
        try:
            report = json.loads(Path(report_path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            report = {}

    return {
        "brief": brief,
        "diff": diff,
        "log": log,
        "report": report,
    }


def build_review_prompt(ctx: dict[str, Any]) -> str:
    """Ask the reviewer for strict JSON only: verdict, summary, issues."""
    return (
        "You are an independent reviewer. Review the committed diff against the brief below.\n"
        "Reply with STRICT JSON only and nothing else:\n"
        "{\n"
        "  \"verdict\": \"approved\" | \"needs_fixes\" | \"rejected\",\n"
        "  \"summary\": \"<concise 1-2 sentences>\",\n"
        "  \"issues\": [{\"severity\": \"high\"|\"medium\"|\"low\", \"file\": \"<path>\", \"detail\": \"<exact bug and required fix>\"}]\n"
        "}\n\n"
        f"## Brief (truncated to {BRIEF_MAX_CHARS} chars)\n{ctx.get('brief', '')}\n\n"
        f"## Git diff {ctx.get('base_sha', '')}..HEAD (truncated to {DIFF_MAX_CHARS} chars)\n{ctx.get('diff', '')}\n\n"
        f"## Git log\n{ctx.get('log', '')}\n\n"
        f"## Worker report\n{json.dumps(ctx.get('report', {}), sort_keys=True)}\n"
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
