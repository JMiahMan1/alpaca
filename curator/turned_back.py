"""The same work sent back again and again: change the approach instead of the list.

A review that finds faults queues a fixup with those faults. When that has not
helped for the third time, another copy of the list will not help either. So a
strong model that did not write the work finds out why the faults come back and
picks one small next piece, and that model also does it, in the same folder.
"""
from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .reviewer import author_models, build_fixup_brief, is_strong_reviewer, reviewer_timeout
from .store import Store, is_route_cooling, utc_now_iso

log = logging.getLogger("curator.turned_back")

MAX_ASKED = 3
MAX_FINDINGS = 6
_SMALL = ("low", "nit", "minor", "info", "style")
_TURNED_BACK = ("rejected", "ai_issues_found")
#: These start the count again: the work was good, or a person gave a new direction.
_NEW_START = ("accepted", "accepted_with_fixes", "ai_reviewed_committed", "committed_and_pushed", "sent_back")


def _setting(name: str, default: int) -> int:
    try:
        return max(1, int(os.environ.get(name, "") or default))
    except ValueError:
        return default


def diagnosis_at() -> int:
    return _setting("CURATOR_TURNED_BACK_DIAGNOSIS_AT", 3)


def stop_at() -> int:
    return _setting("CURATOR_TURNED_BACK_STOP_AT", 6)


def turned_back_counts(store: Store, worktree: str | None = None) -> dict[str, int]:
    """How often the work in each folder was sent back since its last new start.

    Counted over all jobs of a folder: a follow-up job goes on with the same work.
    """
    back, new = ",".join("?" * len(_TURNED_BACK)), ",".join("?" * len(_NEW_START))
    only, args = (" AND j.worktree=?", [worktree]) if worktree is not None else ("", [])
    rows = store.fetchall(
        "WITH r AS (SELECT j.worktree AS folder, v.decision, v.created_at FROM reviews v"
        f" JOIN jobs j ON j.id=v.job_id WHERE j.worktree<>''{only}),"
        f" s AS (SELECT folder, MAX(created_at) AS at FROM r WHERE decision IN ({new}) GROUP BY folder)"
        " SELECT r.folder, COUNT(*) AS n FROM r LEFT JOIN s ON s.folder=r.folder"
        f" WHERE r.decision IN ({back}) AND (s.at IS NULL OR r.created_at > s.at) GROUP BY r.folder",
        (*args, *_NEW_START, *_TURNED_BACK),
    )
    return {str(row["folder"]): int(row["n"]) for row in rows}


def has_new_approach(store: Store, worktree: str) -> bool:
    """Was the cause already looked for since the folder's last new start?"""
    new = ",".join("?" * len(_NEW_START))
    return store.fetchone(
        "SELECT 1 FROM job_events e JOIN jobs j ON j.id=e.job_id WHERE j.worktree=? AND e.type='AI_FIXUP_QUEUED'"
        " AND json_extract(e.payload_json,'$.diagnosis')=1 AND e.created_at > COALESCE((SELECT MAX(v.created_at)"
        f" FROM reviews v JOIN jobs k ON k.id=v.job_id WHERE k.worktree=? AND v.decision IN ({new})),'') LIMIT 1",
        (worktree, worktree, *_NEW_START),
    ) is not None


def only_small_remarks(verdict: dict[str, Any]) -> bool:
    """Did a review want changes, but none that matters for how the work behaves?"""
    issues = verdict.get("issues") or []
    return verdict.get("verdict") == "needs_fixes" and bool(issues) and all(
        str(issue.get("severity") or "").strip().lower() in _SMALL for issue in issues)


def small_remarks_were_sent(store: Store, job_id: str) -> bool:
    """Was the last correction asked for about small remarks only?"""
    last = store.fetchone(
        "SELECT json_extract(payload_json,'$.small') AS small FROM job_events WHERE job_id=? AND type='AI_FIXUP_QUEUED'"
        " ORDER BY rowid DESC LIMIT 1", (job_id,))
    return bool(last and last["small"])


def build_diagnosis_prompt(brief: str, base_sha: str, commit_sha: str, findings: list[dict[str, Any]]) -> str:
    rounds = []
    for number, found in enumerate(findings[-MAX_FINDINGS:], start=1):
        issues = found.get("issues") or []
        lines = [f"- [{i.get('severity')}] {i.get('file')}: {str(i.get('detail'))[:500]}" for i in issues[:12]]
        rounds.append(f"### Review {number}\n{str(found.get('summary') or '')[:600]}\n" + "\n".join(lines))
    return (
        "The same work was sent back several times. Find out why, and choose the next step.\n"
        "Do not review it again and change no file: read the code in this folder"
        f" (the work is `git diff {base_sha}..{commit_sha}`).\n\n"
        "Look for the cause behind the faults that came back: a wrong idea of the code, a missing part, a task that"
        " is too large, a test that asks for the wrong thing. The next step must remove that cause. It must never"
        " take a feature or a test out to make a finding go away.\n\n"
        "Answer with JSON only:\n"
        '{"came_back": [{"finding": "...", "why": "..."}], "next_work": ["at most 3 small points, each naming'
        ' the file and what must be true afterwards"], "summary": "one or two sentences"}\n\n'
        f"## The task\n{brief[:8000]}\n\n## What the reviews found\n" + "\n\n".join(rounds)
    )


def parse_diagnosis(raw: str) -> dict[str, Any] | None:
    """The answer as a dict with next work in it, or None."""
    decoder = json.JSONDecoder()
    found = None
    for at, char in enumerate(raw):
        if char != "{":
            continue
        try:
            data, _end = decoder.raw_decode(raw[at:])
        except ValueError:
            continue
        if isinstance(data, dict) and "next_work" in data:
            found = data
    if found is None:
        return None
    work = found.get("next_work")
    points = [str(point).strip() for point in (work if isinstance(work, list) else [work]) if str(point or "").strip()]
    if not points:
        return None
    came_back = []
    for item in found.get("came_back") or []:
        if isinstance(item, dict):
            came_back.append({"finding": str(item.get("finding") or ""), "why": str(item.get("why") or "")})
        else:
            came_back.append({"finding": str(item), "why": ""})
    return {"came_back": came_back, "next_work": points[:3], "summary": str(found.get("summary") or "")}


def build_diagnosis_brief(job: dict[str, Any], model: str, diagnosis: dict[str, Any], turned_back: int) -> str:
    why = "\n".join(f"- {item['finding']}" + (f" Why: {item['why']}" if item["why"] else "") for item in diagnosis["came_back"])
    work = "\n".join(f"{number}. {point}" for number, point in enumerate(diagnosis["next_work"], start=1))
    rest = build_fixup_brief(job, model, {"verdict": "needs_fixes", "summary": "", "issues": []})
    rules = rest[rest.index("## Instructions"):].replace("- Fix ONLY the issues listed above.", "- Do ONLY the next step above.")
    return (
        f"# A new approach: this work was sent back {turned_back} times\n\n{diagnosis['summary']}\n\n"
        f"## Why the faults came back\n{why or '- not named'}\n\n## The next step\n{work}\n\n"
        "Do not repeat the earlier attempts. Take no feature and no test out to make a finding go away.\n\n" + rules
    )


class TurnedBackMixin:
    """The part of the curator API that acts on work sent back too often."""

    def _change_the_approach(
        self: Any, job: dict[str, Any], commit_sha: str, turned_back: int, queue: Callable[..., Any], review_dir: str
    ) -> dict[str, Any] | None:
        """Ask why the faults come back and queue the next step. None: nobody could say, go on as usual."""
        from . import api as api_module

        job_id, worktree = str(job["id"]), str(job.get("worktree") or "")
        found = [
            json.loads(row["payload_json"] or "{}")
            for row in self.store.fetchall(
                "SELECT e.payload_json FROM job_events e JOIN jobs j ON j.id=e.job_id"
                " WHERE e.type='AI_REVIEW_FINDINGS' AND j.worktree=? ORDER BY e.created_at",
                (worktree,),
            )
        ]
        brief_path = Path(str(job.get("brief_path") or ""))
        brief = brief_path.read_text(encoding="utf-8", errors="replace") if brief_path.is_file() else ""
        prompt = build_diagnosis_prompt(brief, str(job.get("base_sha") or ""), commit_sha, found)
        reports = Path(worktree) / ".curator-reports"
        reports.mkdir(parents=True, exist_ok=True)
        question = reports / f"diagnosis-question-{turned_back}.md"
        question.write_text(prompt, encoding="utf-8")

        # The ranking already leaves out authors, paid and unavailable models, and private work stays local.
        authors = author_models(self, job)
        now = time.time()
        ranked = [
            r
            for r in api_module.rank_reviewer_routes(self, job)
            if str(r.get("native_id") or "") not in authors
            and not is_route_cooling(self.store, str(r.get("id") or ""), now)
        ]
        # Avoid piling onto a provider already busy with another job's review or diagnosis.
        reviewing_lock = getattr(self, "_reviewing_lock", None)
        reviewing_map = getattr(self, "_reviewing", None)
        busy_providers: set[str] = set()
        if reviewing_lock is not None and isinstance(reviewing_map, dict):
            with reviewing_lock:
                busy_providers = {
                    prov for other, prov in reviewing_map.items() if other != job_id and prov
                }
        ranked.sort(
            key=lambda route: (
                not is_strong_reviewer(route),
                str(route.get("provider") or route.get("provider_id") or "") in busy_providers,
            )
        )
        prev_provider = None
        if reviewing_lock is not None and isinstance(reviewing_map, dict):
            with reviewing_lock:
                prev_provider = reviewing_map.get(job_id)
        try:
            for route in ranked[:MAX_ASKED]:
                model = self._reviewer_route_model(route)
                provider = str(route.get("provider") or route.get("provider_id") or "")
                if reviewing_lock is not None and isinstance(reviewing_map, dict):
                    with reviewing_lock:
                        reviewing_map[job_id] = provider
                # It takes minutes: the job's history says what is going on.
                self.supervisor.emit(job_id, "DIAGNOSIS_STARTED", {"job_id": job_id, "model": model, "turned_back": turned_back})
                try:
                    answer = self._ask_for_diagnosis(route, model, prompt, review_dir, str(question))
                except Exception as exc:  # one model that cannot answer is no reason to stop
                    log.warning("diagnosis of %s by %s failed: %s", job_id, model, exc)
                    # On record: the history shows why it takes longer, and the ranking learns from it.
                    self._emit_ai_review_fallback(job_id, model, type(exc).__name__, f"looking for the cause: {exc}")
                    continue
                diagnosis = parse_diagnosis(answer)
                if diagnosis is None:
                    log.warning("diagnosis of %s by %s returned unparseable output", job_id, model)
                    self._emit_ai_review_fallback(
                        job_id,
                        model,
                        "unparseable",
                        f"looking for the cause: {str(answer or '')[:200]}",
                    )
                    continue
                path = reports / f"diagnosis-{turned_back}.md"
                path.write_text(build_diagnosis_brief(job, model, diagnosis, turned_back), encoding="utf-8")
                queue(job, str(path), 1, model=str(route.get("native_id") or "") or None)
                self.store.append_event(
                    job_id, "AI_FIXUP_QUEUED",
                    {"reviewer_model": model, "fixup_round": 1, "diagnosis": True, "turned_back": turned_back,
                     "issues": diagnosis["came_back"], "next_work": diagnosis["next_work"], "brief": str(path)},
                )
                return {"status": "fixup_queued", "round": 1, "diagnosis": True, "turned_back": turned_back,
                        "issues": diagnosis["came_back"], "reviewer_model": model}
        finally:
            if reviewing_lock is not None and isinstance(reviewing_map, dict):
                with reviewing_lock:
                    if prev_provider is None:
                        reviewing_map.pop(job_id, None)
                    else:
                        reviewing_map[job_id] = prev_provider
        return None

    def _ask_for_diagnosis(self: Any, route: dict[str, Any], model: str, prompt: str, cwd: str, question: str) -> str:
        with self._local_probe_guard(route):
            if self.review_executor is not None:
                return str(self.review_executor(route, cwd, question))
            from .probes import harness_executor

            result = harness_executor(self.harness, cwd)(
                model, prompt, reviewer_timeout(self.store, model), cwd
            )
        return str(getattr(result, "stdout", result))

    def _stop_going_round(
        self: Any, job: dict[str, Any], reviewer_model: str, turned_back: int, issues: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """A new approach did not help either: auto-recover with a fresh session/model/direction."""
        job_id = str(job["id"])
        reason = (
            f"sent back too often: {turned_back} reviews in a row found faults, also after a new approach."
            " Auto-recovering with fresh session and model."
        )
        self.store.execute(
            "UPDATE jobs SET state='failed', updated_at=? WHERE id=? AND state='awaiting_review'", (utc_now_iso(), job_id)
        )
        self.supervisor.emit(
            job_id, "FAILED", {"job_id": job_id, "reason": reason, "source": "turned_back", "needs_human": False,
                             "turned_back": turned_back}
        )
        return {"status": "failed", "reviewer_model": reviewer_model, "turned_back": turned_back,
                "reason": reason, "issues": issues}
