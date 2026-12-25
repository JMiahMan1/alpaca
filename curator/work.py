"""The work-done tally: GET /api/work and GET /api/work/finished.

The tally is computed on read from jobs, job_events, attempts and reviews;
no aggregate table is stored. The methods live in :class:`WorkTallyMixin`,
mixed into :class:`curator.api.CuratorAPI`, so the store stays the only
thing they touch. Project resolution follows the repository saved on the
job, so the answer survives deletion of the worktree folder.
"""

from __future__ import annotations

import bisect
import json
import re
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from .own_changes import project_from_worktree

# Cache for worktree -> project name resolution
_project_cache: dict[str, str] = {}


def _project_from_worktree(worktree: str) -> str:
    """Get the repository/project name from a worktree path.

    Uses git's common directory to find the shared repository root, so all
    worktrees of one repository resolve to the same project. Returns
    'unknown' if the project cannot be determined.
    """
    if not worktree:
        return "unknown"

    # Check cache first
    if worktree in _project_cache:
        return _project_cache[worktree]

    project = project_from_worktree(worktree) or "unknown"
    _project_cache[worktree] = project
    return project


def _known_projects(rows: Iterable[dict[str, Any]]) -> set[str]:
    """The repositories that jobs name, and those of the folders that still exist."""
    known: set[str] = set()
    for row in rows:
        saved = str(row.get("project") or "").strip()
        worktree = str(row.get("worktree") or "").strip()
        if saved:
            known.add(saved)
        elif worktree and Path(worktree).exists():
            known.add(_project_from_worktree(worktree))
    return known - {"unknown"}


def _project_of_removed_folder(worktree: str, known: Iterable[str]) -> str:
    """The project of a job whose folder was cleaned up after its work was merged.

    Folders are named after the repository they came from (``<project>-<task>``),
    so only a project that another folder proves to exist can match. The longest
    name wins. 'unknown' when none does, or when the folder is still there.
    A folder with Curator's own reports and no checkout is what a clean-up left behind.
    """
    place = Path(worktree)
    left_over = (place / ".curator-reports").is_dir() and not (place / ".git").exists()
    if not worktree or (place.exists() and not left_over):
        return "unknown"
    folder = Path(worktree).name.lower()
    matches = [name for name in known if name != "unknown" and (folder + "-").startswith(name.lower() + "-")]
    return max(matches, key=len, default="unknown")


class WorkTallyMixin:
    """The tally methods of the curator API, on the store alone."""

    def get_work(
        self,
        *,
        by: str,
        from_iso: str | None = None,
        to_iso: str | None = None,
        project: str | None = None,
        tz: str = "UTC",
    ) -> dict[str, Any]:
        """The work-done tally: one row per hour, day, or week.

        Periods follow the person's time zone: a day runs from local midnight
        to the next local midnight, so a clock-change day is 23 or 25 hours
        and stays right; weeks start on Monday. Empty periods are included as
        zeros. Each row carries the change against the period before, and the
        response the totals for the range and their change against the equal
        window before it.
        """
        if by not in ("hour", "day", "week"):
            raise ValueError("by must be hour, day, or week")
        try:
            tz_info = ZoneInfo(tz)
        except Exception as exc:  # zoneinfo raises KeyError, ValueError, OSError
            raise ValueError(f"unknown time zone: {tz}") from exc
        now_dt = datetime.now(UTC)
        to_dt = _parse_work_iso(to_iso) if to_iso else now_dt
        from_dt = _parse_work_iso(from_iso) if from_iso else now_dt - timedelta(days=7)
        if from_dt > to_dt:
            raise ValueError("from must not be after to")
        bounds = _work_period_bounds(by, from_dt, to_dt, tz_info)
        if len(bounds) > WORK_MAX_PERIODS:
            raise ValueError(f"range too wide for by={by}; narrow from and to")
        span = to_dt - from_dt
        if span <= timedelta(0):
            span = timedelta(hours=1)
        prev_bound = _previous_work_period_bound(by, bounds[0][0], tz_info)
        ext_from = min(from_dt - span, prev_bound[0])
        data = self._work_source_data(
            ext_from.astimezone(UTC).isoformat(timespec="microseconds"),
            to_dt.astimezone(UTC).isoformat(timespec="microseconds"),
            now_dt,
        )
        # The events are sorted once per request; the three windows below only
        # differ in their bounds, so the classify work is shared.
        classified = self._work_classify(data, project)
        rows = self._work_aggregate(bounds, data, project, tz_info, by, classified)
        prev_rows = self._work_aggregate([prev_bound], data, project, tz_info, by, classified)
        prev_window = self._work_aggregate([(from_dt - span, from_dt)], data, project, tz_info, by, classified)
        totals = _work_sum_periods(rows)
        prev_totals = _work_sum_periods(prev_window)
        for index, row in enumerate(rows):
            previous = rows[index - 1] if index > 0 else (prev_rows[0] if prev_rows else None)
            row["change"] = (
                None
                if previous is None
                else {f: _work_delta(row[f], previous[f]) for f in _WORK_NUMERIC_FIELDS}
            )
        return {
            "by": by,
            "from": from_dt.astimezone(UTC).isoformat(timespec="microseconds"),
            "to": to_dt.astimezone(UTC).isoformat(timespec="microseconds"),
            "project": project,
            "tz": tz,
            "periods": rows,
            "totals": totals,
            "totals_change": {f: _work_delta(totals[f], prev_totals[f]) for f in _WORK_NUMERIC_FIELDS},
            "projects": self._work_projects(),
        }

    def _work_projects(self) -> list[str]:
        """Every project the tally can filter by, resolved from the jobs.

        A job's project is the repository saved on it, so two folders of one
        repository are one project; a folder whose name is all that is left
        still resolves through the live repository or the removed-folder
        match. Sorted and de-duplicated for the filter dropdown.
        """
        rows = self.store.fetchall(
            "SELECT DISTINCT worktree, project FROM jobs"
            " WHERE worktree IS NOT NULL AND worktree <> ''"
        )
        known = _known_projects(rows)
        resolved = {
            p
            for p in (
                _project_for_job(
                    {"worktree": row["worktree"], "project": row.get("project")}, known
                )
                for row in rows
            )
            if p
        }
        return sorted(resolved)

    def get_work_finished(
        self,
        from_iso: str | None = None,
        to_iso: str | None = None,
        project: str | None = None,
        limit: int = 100,
    ) -> dict[str, Any]:
        """The finished features, newest first.

        A feature is the rounds and continuations of one task: the jobs that
        share a worktree. It counts as finished once, at its accepting verdict
        or when its work was pushed, never at "the model says done". A pull
        request link is taken from the verdict note or the reconcile step when
        one names it; merged and deployed stay unknown until Curator knows.
        """
        limit = max(1, min(500, int(limit)))
        # The brief helpers live with the API; import here to avoid a
        # circular module dependency.
        from .api import _brief_heading_and_fallback
        now_dt = datetime.now(UTC)
        to_dt = _parse_work_iso(to_iso) if to_iso else now_dt
        from_dt = _parse_work_iso(from_iso) if from_iso else datetime.fromtimestamp(0, UTC)
        if from_dt > to_dt:
            raise ValueError("from must not be after to")
        data = self._work_source_data(
            from_dt.astimezone(UTC).isoformat(timespec="microseconds"),
            to_dt.astimezone(UTC).isoformat(timespec="microseconds"),
            now_dt,
        )
        settles_by_job, _, _, _, _ = self._work_classify(data, project)
        group_jobs: dict[str, list[str]] = {}
        for job_id in settles_by_job:
            job = data["jobs"].get(job_id) or {}
            key = str(job.get("worktree") or "") or f"job:{job_id}"
            group_jobs.setdefault(key, []).append(job_id)
        if not group_jobs:
            return {"finished": [], "count": 0, "limit": limit}
        # A feature is the rounds and continuations of one task: every job
        # that ran in the feature's worktree counts, also the ones that were
        # only sent back and never resubmitted.
        sibling_rows = self.store.work_jobs_by_worktree(sorted(group_jobs))
        sibling_jobs = {str(row["id"]): row for row in sibling_rows}
        for key, job_ids in group_jobs.items():
            for sibling in sibling_jobs.values():
                if str(sibling.get("worktree") or "") == key and sibling["id"] not in job_ids:
                    job_ids.append(str(sibling["id"]))
        all_job_ids = sorted({jid for ids in group_jobs.values() for jid in ids})
        # A feature's whole history can predate the range: pull the commits
        # and pushes of its jobs over all time.
        history = self.store.work_events_for_jobs(all_job_ids, ("COMMIT", "PUSHED_RECONCILED"))
        commits_by_job: dict[str, list[str]] = {}
        excluded_by_job: dict[str, set[str]] = {}
        for job_id in all_job_ids:
            raw = (sibling_jobs.get(job_id) or data["jobs"].get(job_id) or {}).get(
                "work_excluded_shas_json"
            )
            shas: set[str] = set()
            if raw:
                try:
                    shas = {str(s) for s in json.loads(raw)}
                except ValueError:
                    shas = set()
            excluded_by_job[job_id] = shas
        merged_jobs: set[str] = set()
        push_notes_by_job: dict[str, list[str]] = {}
        for event in history:
            job_id = str(event["job_id"])
            try:
                payload = json.loads(event["payload_json"] or "{}")
            except ValueError:
                payload = {}
            if event["type"] == "COMMIT":
                sha = str(payload.get("sha") or "")
                if sha and sha not in excluded_by_job.get(job_id, set()):
                    commits_by_job.setdefault(job_id, []).append(sha)
            elif event["type"] == "PUSHED_RECONCILED":
                if payload.get("base_ref"):
                    merged_jobs.add(job_id)
                note = str(payload.get("note") or "")
                if note:
                    push_notes_by_job.setdefault(job_id, []).append(note)
        reviews_by_job: dict[str, list[dict[str, Any]]] = {}
        for row in data["reviews"]:
            reviews_by_job.setdefault(str(row["job_id"]), []).append(row)
        rows: list[dict[str, Any]] = []
        for key, job_ids in group_jobs.items():
            settles = sorted(
                (settles_by_job[jid][-1][0], settles_by_job[jid][-1][1], jid)
                for jid in job_ids
                if jid in settles_by_job
            )
            last_epoch, last_decision, _last_job_id = settles[-1]
            finished_at = datetime.fromtimestamp(last_epoch, UTC)
            if not (from_dt <= finished_at <= to_dt):
                continue
            job_rows = [
                sibling_jobs.get(jid) or data["jobs"].get(jid) or {} for jid in job_ids
            ]
            latest = max(job_rows, key=lambda j: str(j.get("created_at") or ""))
            created = [str(j.get("created_at")) for j in job_rows if j.get("created_at")]
            first_created = min(created) if created else None
            title = str(latest.get("title") or "").strip()
            if not title and latest.get("brief_path"):
                title = _brief_heading_and_fallback(str(latest["brief_path"]))[0] or ""
            rounds = sum(len(reviews_by_job.get(jid, [])) for jid in job_ids)
            rounds = max(rounds, 1)
            shas = {sha for jid in job_ids for sha in commits_by_job.get(jid, [])}
            commits_value: int | None = len(shas) if shas else None
            if commits_value is None and len(job_rows) == 1:
                saved = job_rows[0].get("commits_on_finish")
                commits_value = int(saved) if saved is not None else None
            latest_review = max(
                (r for jid in job_ids for r in reviews_by_job.get(jid, [])),
                key=lambda r: (str(r.get("created_at") or ""), int(r.get("round") or 0)),
                default=None,
            )
            verdict_note = None
            if latest_review is not None:
                try:
                    evidence = json.loads(str(latest_review.get("ci_evidence_json") or "{}"))
                except ValueError:
                    evidence = {}
                verdict_note = evidence.get("note") or None
            note_texts = [str(verdict_note or "")]
            for jid in job_ids:
                note_texts.extend(push_notes_by_job.get(jid, []))
                for r in reviews_by_job.get(jid, []):
                    try:
                        evidence = json.loads(str(r.get("ci_evidence_json") or "{}"))
                    except ValueError:
                        continue
                    note_texts.append(str(evidence.get("note") or ""))
            pr_url = None
            for text in note_texts:
                match = _PR_URL_RE.search(text)
                if match:
                    pr_url = match.group(0)
                    break
            rows.append(
                {
                    "feature": key,
                    "job_ids": sorted(job_ids),
                    "title": title,
                    "project": _project_for_job(latest, data.get("known_projects", ())),
                    "finished_at": finished_at.isoformat(timespec="microseconds"),
                    "duration_seconds": (
                        int(last_epoch - _parse_work_iso(first_created).timestamp())
                        if first_created
                        else None
                    ),
                    "rounds": rounds,
                    "commits": commits_value,
                    "decision": last_decision,
                    "verdict_note": verdict_note,
                    "pr_url": pr_url,
                    "merged": True if set(job_ids) & merged_jobs else None,
                    "deployed": None,
                    "plan_item": latest.get("plan_item"),
                }
            )
        rows.sort(key=lambda r: str(r["finished_at"]), reverse=True)
        rows = rows[:limit]
        return {"finished": rows, "count": len(rows), "limit": limit}

    def _work_source_data(self, from_s: str, to_s: str, now_dt: datetime) -> dict[str, Any]:
        """Everything the tally needs for a UTC range, loaded in a few queries."""
        events = self.store.work_events(from_s, to_s)
        commits = self.store.work_commits(from_s, to_s)
        job_ids: set[str] = {str(event["job_id"]) for event in events}
        job_ids.update(job_id for _at, job_id, _sha in commits)
        attempts = self.store.work_attempts(from_s, to_s)
        job_ids.update(str(attempt["job_id"]) for attempt in attempts)
        jobs = {str(row["id"]): row for row in self.store.work_jobs(sorted(job_ids))}
        route_ids = sorted({str(a["route_id"]) for a in attempts if a.get("route_id")})
        excluded: dict[str, set[str]] = {}
        for job in jobs.values():
            raw = job.get("work_excluded_shas_json")
            if not raw:
                continue
            try:
                excluded[str(job["id"])] = {str(s) for s in json.loads(raw)}
            except ValueError:
                continue
        # A reconcile that only confirms an older decision is not a new finish.
        approved_cache: dict[tuple[str, str], bool] = {}
        for event in events:
            if event["type"] != "PUSHED_RECONCILED":
                continue
            try:
                payload = json.loads(event["payload_json"] or "{}")
            except ValueError:
                continue
            if str(payload.get("decision")) in ("already_reviewed", "kept_review"):
                key = (str(event["job_id"]), str(event["created_at"]))
                if key not in approved_cache:
                    approved_cache[key] = self.store.job_approved_before(
                        str(event["job_id"]), str(event["created_at"])
                    )
        # The last event time of each loaded job: a job whose attempt never
        # ended (its process died) is counted up to this, not up to now.
        # The rows come oldest first, so the last one wins.
        last_commit = {job_id: at for at, job_id, _sha in commits}
        last_event_epoch = {job_id: _parse_work_iso(at).timestamp() for job_id, at in last_commit.items()}
        for event in events:
            job_id = str(event["job_id"])
            moment = event["epoch"] = _parse_work_iso(event["created_at"]).timestamp()
            if job_id not in last_event_epoch or moment > last_event_epoch[job_id]:
                last_event_epoch[job_id] = moment
        # The saved repositories of the loaded jobs, so a job whose folder was
        # cleaned up can still be matched to the project it belongs to.
        known_projects = _known_projects(
            self.store.fetchall("SELECT DISTINCT worktree, project FROM jobs WHERE worktree IS NOT NULL")
        )
        return {
            "events": events,
            "commits": commits,
            "jobs": jobs,
            "attempts": attempts,
            "models": self.store.work_route_models(route_ids),
            "reviews": self.store.work_reviews(sorted(job_ids)),
            "excluded": excluded,
            "approved_cache": approved_cache,
            "known_projects": known_projects,
            "last_event_epoch": last_event_epoch,
            "now": now_dt,
        }

    def _work_classify(
        self, data: dict[str, Any], project: str | None
    ) -> tuple[
        dict[str, list[tuple[float, str]]], list[float], list[float], list[str], dict[str, list[float]]
    ]:
        """Sort the loaded events into settles, sent-backs, stops, and commits.

        Settles are (epoch, decision) pairs per job; a job's finish is its
        earliest settle. Sent-backs and stops are the epochs of rejected
        verdicts and cancellations. Commits are the saved times of the counted
        ones, oldest first; they are compared as text, which is their order.
        """
        settles: dict[str, list[tuple[float, str]]] = {}
        sent_back: list[float] = []
        stopped: list[float] = []
        commits: list[str] = []
        seen_shas: set[str] = set()
        excluded = data["excluded"]
        rejected_by_job: dict[str, list[float]] = {}
        approved_cache = data["approved_cache"]
        # Asked once per job: a job's project may need a look at the disk.
        counted = {
            job_id
            for job_id, job in data["jobs"].items()
            if not project or _project_for_job(job, data.get("known_projects", ())) == project
        }
        for at, job_id, sha in data["commits"]:
            if job_id not in counted:
                continue
            # Once by sha, however many events carry it; merge commits and
            # commits that came in from the main branch never count.
            if sha:
                if sha in seen_shas or sha in excluded.get(job_id, ()):
                    continue
                seen_shas.add(sha)
            commits.append(at)
        for event in data["events"]:
            job_id = str(event["job_id"])
            if job_id not in counted:
                continue
            event_type = str(event["type"])
            epoch = event["epoch"]
            try:
                payload = json.loads(event["payload_json"] or "{}")
            except ValueError:
                payload = {}
            if event_type == "CANCELLED":
                stopped.append(epoch)
            elif event_type == "REVIEWED":
                decision = str(payload.get("decision") or "")
                if decision == "rejected":
                    sent_back.append(epoch)
                    rejected_by_job.setdefault(job_id, []).append(epoch)
                elif decision in ("accepted", "accepted_with_fixes"):
                    settles.setdefault(job_id, []).append((epoch, decision))
            elif event_type == "AI_REVIEW_APPROVED":
                settles.setdefault(job_id, []).append((epoch, "accepted"))
            elif event_type == "PUSHED_RECONCILED":
                decision = str(payload.get("decision") or "")
                if decision == "committed_and_pushed":
                    settles.setdefault(job_id, []).append((epoch, "committed_and_pushed"))
                elif decision in ("already_reviewed", "kept_review") and not approved_cache.get(
                    (job_id, str(event["created_at"]))
                ):
                    # Only a new finish when no earlier decision was accepted.
                    settles.setdefault(job_id, []).append((epoch, "committed_and_pushed"))
        return settles, sent_back, stopped, commits, rejected_by_job

    def _work_aggregate(
        self,
        bounds: list[tuple[datetime, datetime]],
        data: dict[str, Any],
        project: str | None,
        tz_info: ZoneInfo,
        by: str,
        classified: tuple[dict[str, Any], list[float], list[float], list[str], dict[str, list[float]]] | None = None,
    ) -> list[dict[str, Any]]:
        """One metric row per (start, end) bound, from the loaded data."""
        if classified is None:
            settles_by_job, sent_back, stopped, commits, rejected_by_job = self._work_classify(
                data, project
            )
        else:
            settles_by_job, sent_back, stopped, commits, rejected_by_job = classified
        starts = [b[0].timestamp() for b in bounds]
        ends = [b[1].timestamp() for b in bounds]
        count = len(bounds)

        def period_index(epoch: float) -> int | None:
            index = bisect.bisect_right(starts, epoch) - 1
            if index < 0 or index >= count or epoch >= ends[index]:
                return None
            return index

        rows: list[dict[str, Any]] = [_work_metrics_new() for _ in range(count)]
        model_seconds: list[dict[str, int]] = [{} for _ in range(count)]
        jobs = data["jobs"]

        # A feature counts once, in the period of its LAST accepting verdict,
        # and only when no job of it is open again: a later sent-back means
        # the work was not finished then, so an earlier verdict does not
        # count and a job accepted before the range and merely confirmed in
        # it does not count twice.
        latest_settle: dict[str, tuple[float, str]] = {}
        for job_id, entries in settles_by_job.items():
            if entries:
                latest_settle[job_id] = max(entries)
        finishes: list[tuple[float, str, str, str]] = []
        for job_id, (epoch, decision) in latest_settle.items():
            job = jobs.get(job_id) or {}
            worktree = str(job.get("worktree") or "") or f"job:{job_id}"
            finishes.append((epoch, decision, job_id, worktree))
        finishes.sort()
        for epoch, decision, job_id, _worktree in finishes:
            job = jobs.get(job_id) or {}
            index = period_index(epoch)
            if index is None:
                continue
            row = rows[index]
            row["jobs_finished"] += 1
            if decision == "accepted":
                row["accepted"] += 1
            elif decision == "accepted_with_fixes":
                row["accepted_with_fixes"] += 1
            else:
                row["committed_and_pushed"] += 1
            # Lines and files come from the stats saved at finish. A job
            # whose numbers were never saved does not poison the period:
            # the sum carries the known jobs and the unknown count says how
            # many jobs are missing a number ("+1,240 lines, 3 unknown").
            for metric, column in (
                ("lines_added", "lines_added_on_finish"),
                ("lines_removed", "lines_removed_on_finish"),
                ("files_changed", "files_changed_on_finish"),
            ):
                value = job.get(column)
                if value is None:
                    row[f"{metric}_unknown"] += 1
                else:
                    row[metric] += int(value)
        for epoch in sent_back:
            index = period_index(epoch)
            if index is not None:
                rows[index]["sent_back"] += 1
        # The feature itself counts once, in the period of its last
        # accepting verdict, and only while no job of it is open again: a
        # sent-back after that verdict reopens it, so its finish moves to
        # the next accepting verdict; one that never comes leaves the
        # feature unfinished and it is counted nowhere.
        feature_accepts: dict[str, tuple[float, str]] = {}
        for job_id, (epoch, decision) in latest_settle.items():
            job = jobs.get(job_id) or {}
            wt = str(job.get("worktree") or "") or f"job:{job_id}"
            if wt not in feature_accepts or epoch > feature_accepts[wt][0]:
                feature_accepts[wt] = (epoch, decision)
        feature_rejects: dict[str, float] = {}
        for job_id, rejects in rejected_by_job.items():
            if not rejects:
                continue
            job = jobs.get(job_id) or {}
            wt = str(job.get("worktree") or "") or f"job:{job_id}"
            latest_reject = max(rejects)
            if wt not in feature_rejects or latest_reject > feature_rejects[wt]:
                feature_rejects[wt] = latest_reject
        for wt, (epoch, _decision) in feature_accepts.items():
            if feature_rejects.get(wt, 0.0) >= epoch:
                continue
            index = period_index(epoch)
            if index is not None:
                rows[index]["features_finished"] += 1
        for epoch in stopped:
            index = period_index(epoch)
            if index is not None:
                rows[index]["stopped"] += 1
        for row, bound in zip(rows, bounds, strict=True):
            start, end = (
                bisect.bisect_left(commits, moment.astimezone(UTC).isoformat(timespec="microseconds"))
                for moment in bound
            )
            row["commits"] += end - start
        # Hours the models worked: attempt time clamped to each period.
        now_dt = data["now"]
        for attempt in data["attempts"]:
            job = jobs.get(str(attempt["job_id"]))
            if project and _project_for_job(job, data.get("known_projects", ())) != project:
                continue
            start_epoch = _parse_work_iso(str(attempt["started_at"])).timestamp()
            ended = attempt.get("ended_at")
            if ended:
                end_epoch = _parse_work_iso(str(ended)).timestamp()
            else:
                # A dead process writes no end: stop at the job's last
                # event, and only at now when nothing else is known.
                last_seen = (data.get("last_event_epoch") or {}).get(
                    str(attempt["job_id"])
                )
                end_epoch = last_seen if last_seen is not None else now_dt.timestamp()
            if end_epoch < start_epoch:
                end_epoch = start_epoch
            model = data["models"].get(str(attempt.get("route_id") or "")) or _WORK_UNKNOWN_MODEL
            first = max(bisect.bisect_right(starts, start_epoch) - 1, 0)
            for index in range(first, count):
                if starts[index] >= end_epoch:
                    break
                if ends[index] <= start_epoch:
                    continue
                overlap = min(end_epoch, ends[index]) - max(start_epoch, starts[index])
                if overlap <= 0:
                    continue
                seconds = int(overlap)
                rows[index]["model_work_seconds"] += seconds
                model_seconds[index][model] = model_seconds[index].get(model, 0) + seconds
        hour_labels = _work_hour_labels(bounds, tz_info) if by == "hour" else None
        for index, row in enumerate(rows):
            top = sorted(model_seconds[index].items(), key=lambda kv: (-kv[1], kv[0]))[:3]
            row["top_models"] = [{"model": m, "seconds": s} for m, s in top if s > 0]
            start, end = bounds[index]
            row["period_start"] = start.astimezone(UTC).isoformat(timespec="microseconds")
            row["period_end"] = end.astimezone(UTC).isoformat(timespec="microseconds")
            if by == "hour":
                row["label"] = hour_labels[index]
            else:
                local = start.astimezone(tz_info)
                if by == "day":
                    row["label"] = local.strftime("%Y-%m-%d")
                else:
                    row["label"] = "week of " + local.strftime("%Y-%m-%d")
        return rows


# ---------------------------------------------------------------- work helpers

#: The widest range one /api/work call may span, counted in periods.
WORK_MAX_PERIODS = 1000
#: The numeric fields a period row and the totals carry.
_WORK_NUMERIC_FIELDS = (
    "features_finished",
    "jobs_finished",
    "accepted",
    "accepted_with_fixes",
    "committed_and_pushed",
    "sent_back",
    "stopped",
    "commits",
    "lines_added",
    "lines_removed",
    "files_changed",
    # How many finished jobs of the period have no saved number for the
    # metric above; the sum carries the known jobs, the count the unknown.
    "lines_added_unknown",
    "lines_removed_unknown",
    "files_changed_unknown",
    "model_work_seconds",
)
#: The model name shown for attempt time whose route is gone.
_WORK_UNKNOWN_MODEL = "unknown"
#: A pull request link named in a verdict note or the reconcile step.
_PR_URL_RE = re.compile(r"https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/pull/[0-9]+")


@lru_cache(maxsize=1024)
def _parse_work_iso(value: str) -> datetime:
    """Parse a persisted or supplied ISO timestamp; a naive value is UTC."""
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed


def _project_for_job(job: dict[str, Any] | None, known: Iterable[str] = ()) -> str | None:
    """The project a job belongs to: the repository it ran in.

    The repository is saved on the job when it is created, so the answer
    survives deletion of the worktree. A job without a saved project (one
    created before the column existed) falls back to the live repository,
    then to the project the folder's name records, then to the folder name.
    """
    if not job:
        return None
    saved = str(job.get("project") or "").strip()
    if saved:
        return saved
    worktree = str(job.get("worktree") or "").strip()
    if not worktree:
        return None
    if Path(worktree).exists():
        live = _project_from_worktree(worktree)
        if live and live != "unknown":
            return live
    removed = _project_of_removed_folder(worktree, known)
    if removed != "unknown":
        return removed
    return _project_of_worktree(worktree)


def _project_of_worktree(worktree: str | None) -> str | None:
    """The project a job belongs to: the worktree's own directory name.

    The last resort of :func:`_project_for_job`, for a job with no saved
    repository and a folder that no longer proves which repository it was.
    """
    cleaned = str(worktree or "").strip().rstrip("/")
    if not cleaned:
        return None
    return Path(cleaned).name or None


def _work_metrics_new() -> dict[str, Any]:
    row: dict[str, Any] = {name: 0 for name in _WORK_NUMERIC_FIELDS}
    row["top_models"] = []
    return row


def _work_delta(current: Any, previous: Any) -> int | None:
    """The change of one metric; unknown on either side stays unknown."""
    if current is None or previous is None:
        return None
    return int(current) - int(previous)


def _work_sum_periods(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Totals across period rows; every metric is a plain count or sum.

    Unknown numbers live in the *_unknown counts, so the sums never poison
    themselves: a period with three unknown jobs still totals the lines it
    knows and reports the three.
    """
    totals: dict[str, Any] = {name: 0 for name in _WORK_NUMERIC_FIELDS}
    for row in rows:
        for name in _WORK_NUMERIC_FIELDS:
            value = row.get(name)
            if value is None:
                continue
            totals[name] = int(totals[name]) + int(value)
    return totals


def _work_period_bounds(
    by: str, from_dt: datetime, to_dt: datetime, tz_info: ZoneInfo
) -> list[tuple[datetime, datetime]]:
    """Every period window touching [from_dt, to_dt], in the person's zone.

    Days run local midnight to local midnight, so a clock-change day is 23 or
    25 hours and stays right; weeks start on Monday. Hours step in UTC, which
    is absolute time: every hour of the range appears exactly once, over a
    clock change no hour is skipped or doubled, and a repeated local hour
    (fall-back) simply appears as two consecutive windows whose labels the
    caller tells apart. Weeks start on Monday.
    """
    out: list[tuple[datetime, datetime]] = []
    if by == "hour":
        # Floor to the local hour, then step in UTC. Adding an hour to a
        # local time is wall clock arithmetic and would skip or invent an
        # hour around a clock change; UTC has no clock changes.
        current = (
            from_dt.astimezone(tz_info).replace(minute=0, second=0, microsecond=0).astimezone(UTC)
        )
        while current < to_dt:
            out.append((current, current + timedelta(hours=1)))
            current = current + timedelta(hours=1)
        return out
    if by == "day":
        day = from_dt.astimezone(tz_info).date()
        last = to_dt.astimezone(tz_info).date()
        while day <= last:
            start = datetime(day.year, day.month, day.day, tzinfo=tz_info)
            following = day + timedelta(days=1)
            end = datetime(following.year, following.month, following.day, tzinfo=tz_info)
            out.append((start, end))
            day = following
        return out
    monday = from_dt.astimezone(tz_info).date()
    monday -= timedelta(days=monday.weekday())
    while True:
        start = datetime(monday.year, monday.month, monday.day, tzinfo=tz_info)
        if start >= to_dt:
            return out
        following = monday + timedelta(days=7)
        end = datetime(following.year, following.month, following.day, tzinfo=tz_info)
        out.append((start, end))
        monday = following


def _previous_work_period_bound(
    by: str, start: datetime, tz_info: ZoneInfo
) -> tuple[datetime, datetime]:
    """The period immediately before ``start``, for the first row's change."""
    if by == "hour":
        return (start - timedelta(hours=1), start)
    if by == "day":
        day = start.astimezone(tz_info).date() - timedelta(days=1)
    else:
        day = start.astimezone(tz_info).date() - timedelta(days=7)
    return (datetime(day.year, day.month, day.day, tzinfo=tz_info), start)


def _work_hour_labels(bounds: list[tuple[datetime, datetime]], tz_info: ZoneInfo) -> list[str]:
    """One label per hour window; a repeated local hour gets its zone suffix.

    Hours step in UTC, so over a fall-back the same wall clock hour appears
    twice. Each of those rows carries its zone abbreviation (or offset, where
    the zone has none) so the two are never mistaken for a duplicated row.
    """
    base = [start.astimezone(tz_info).strftime("%Y-%m-%d %H:%M") for start, _ in bounds]
    counts: dict[str, int] = {}
    for label in base:
        counts[label] = counts.get(label, 0) + 1
    labels: list[str] = []
    for index, (start, _) in enumerate(bounds):
        if counts[base[index]] == 1:
            labels.append(base[index])
            continue
        local = start.astimezone(tz_info)
        zone = local.strftime("%Z") or local.strftime("%z")
        labels.append(f"{base[index]} {zone}" if zone else base[index])
    return labels
