"""Regression tests for capable AI review selection, split-diff filtering, and trunk detection."""

from __future__ import annotations

import json
import subprocess

import pytest

from curator import api as api_mod
from curator.api import CuratorAPI
from curator.own_changes import upstream_branch
from curator.reviewer import build_review_prompt, filter_part_issues, is_strong_reviewer
from tests.curator_fakes import FakeHarness, git_head, init_worktree, route_row
from tests.test_curator_reviewer import make_store


@pytest.mark.parametrize(
    ("native_id", "expected"),
    [
        ("nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b", True),
        ("openrouter/nvidia/nemotron-3.5-super-vl:free", True),
        ("duckai/gpt-6-luna", True),
        ("nvidia/poolside/laguna-xs-2.1", True),
        ("alpaca-local/Qwen4-35B-A3B-GSQ-RCO-Q4_K_S", True),
        ("alpaca-local/qwen3-6-35b-a3b-ud-iq4-nl-mtp", True),
        ("freepi/deepseek-v4.1-flash", True),
        ("orcarouter/z-ai/glm-5.3-flash-free", True),
        ("nvidia/nvidia/nemotron-3-nano-omni-30b-a3b-reasoning", False),
        ("nvidia/nvidia/nemotron-3.5-lightning-30b-a3b", False),
        ("openrouter/liquid/lfm-3-1.7b:free", False),
        ("groq/allam-2-7b", False),
        ("opencode/iceman-free", False),
    ],
)
def test_is_strong_reviewer_recognizes_capable_flagships_and_excludes_small_models(native_id, expected):
    route = {"native_id": native_id, "provider": native_id.split("/", 1)[0]}
    assert is_strong_reviewer(route) is expected


def test_filter_part_issues_drops_out_of_part_findings_and_approves_when_none_remain():
    part = {
        "key": "part1",
        "files": ["curator/claude_client.py", "tests/test_curator_claude_client.py"],
        "other_files": ["curator/supervisor.py", "curator/codex_client.py", "tests/test_curator_codex_client.py"],
    }
    verdict = {
        "verdict": "needs_fixes",
        "summary": "Missing supervisor and codex fixes.",
        "issues": [
            {"severity": "high", "file": "curator/supervisor.py:3353", "detail": "missing release"},
            {"severity": "medium", "file": "b/curator/codex_client.py", "detail": "token_count"},
            {"severity": "low", "file": "test_curator_codex_client.py", "detail": "assert tokens"},
        ],
    }
    filtered = filter_part_issues(verdict, part)
    assert filtered["verdict"] == "approved"
    assert filtered["issues"] == []
    assert "out-of-part" in filtered["summary"]


def test_filter_part_issues_keeps_real_in_part_and_general_issues():
    part = {
        "key": "part2",
        "files": ["curator/supervisor.py", "curator/codex_client.py"],
        "other_files": ["curator/claude_client.py"],
    }
    verdict = {
        "verdict": "needs_fixes",
        "summary": "Found two issues.",
        "issues": [
            {"severity": "medium", "file": "curator/claude_client.py", "detail": "out-of-part hallucination"},
            {"severity": "high", "file": "curator/supervisor.py", "detail": "real bug in this part"},
            {"severity": "low", "file": "(general)", "detail": "general note"},
        ],
    }
    filtered = filter_part_issues(verdict, part)
    assert filtered["verdict"] == "needs_fixes"
    assert [i["file"] for i in filtered["issues"]] == ["curator/supervisor.py", "(general)"]


def test_build_review_prompt_places_part_instructions_before_brief():
    prompt = build_review_prompt({
        "brief": "Fix supervisor.py and claude_client.py",
        "diff": "diff --git a/curator/claude_client.py b/curator/claude_client.py\n+ok\n",
        "base_sha": "aaa",
        "commit_sha": "bbb",
        "part": {
            "files": ["curator/claude_client.py"],
            "other_files": ["curator/supervisor.py"],
        },
    })
    part_pos = prompt.index("## Only a part of a larger change")
    brief_pos = prompt.index("## Brief ")
    assert part_pos < brief_pos
    assert "Files in THIS part:\n- curator/claude_client.py" in prompt
    assert "Files in OTHER parts (do NOT report issues against these):\n- curator/supervisor.py" in prompt


def test_upstream_branch_prefers_trunk_over_closer_feature_branch():
    refs = "origin/feat/widgets-labels\norigin/microservices\norigin/curator/job-1\n"
    counts = {
        "origin/feat/widgets-labels..HEAD": "2",
        "origin/microservices..HEAD": "14",
        "origin/curator/job-1..HEAD": "1",
    }

    def fake_git(*args: str) -> str | None:
        if args[:2] == ("symbolic-ref", "--quiet"):
            return None
        if args[:2] == ("rev-parse", "--abbrev-ref"):
            return "curator/job-labels"
        if args[0] == "for-each-ref":
            return refs
        if args[:2] == ("rev-list", "--count"):
            return counts.get(args[2])
        return None

    assert upstream_branch(fake_git, "HEAD") == "origin/microservices"


def test_weak_objection_does_not_override_later_reviewer_approval(tmp_path, monkeypatch):
    store = make_store(tmp_path)
    wt = init_worktree(tmp_path / "wt")
    base_sha = git_head(wt)
    (tmp_path / "wt" / "a.py").write_text("x = 2\n", encoding="utf-8")
    subprocess.run(["git", "add", "a.py"], cwd=wt, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "change"], cwd=wt, check=True)

    brief = tmp_path / "brief.md"
    brief.write_text("Change x to 2.\n", encoding="utf-8")

    job_id = "job_weak_disputed"
    store.execute(
        "INSERT INTO jobs (id, state, base_sha, worktree, privacy, brief_path, created_at, updated_at)"
        " VALUES (?, 'awaiting_review', ?, ?, 'dev', ?, '2026-12-27T00:00:00Z', '2026-12-27T00:00:00Z')",
        (job_id, base_sha, wt, str(brief)),
    )
    store.append_event(job_id, "ATTEMPT_STARTED", {"route_id": "test-route"})

    r1 = route_row("nvidia/weak-nano", family="small", free=True, privacy_class="hosted")
    r2 = route_row("openrouter/weak-two", family="small", free=True, privacy_class="hosted")
    monkeypatch.setattr(api_mod, "rank_reviewer_routes", lambda *_a, **_kw: [r1, r2])
    monkeypatch.setattr(CuratorAPI, "_reviewers_not_asked", lambda *_a, **_kw: [])
    monkeypatch.setattr(api_mod, "approval_counts", lambda *_a, **_kw: False)

    def fake_review(route, _cwd, _path):
        if route["native_id"] == "nvidia/weak-nano":
            return json.dumps({
                "verdict": "needs_fixes",
                "summary": "hallucinated complaint",
                "issues": [{"severity": "medium", "file": "a.py", "detail": "bogus"}],
            })
        return json.dumps({"verdict": "approved", "summary": "looks good", "issues": []})

    curator = CuratorAPI(store, harness=FakeHarness(worktree=wt))
    curator.review_executor = fake_review
    outcome = curator.ai_review_job(job_id, auto_fixup=True)
    assert outcome["status"] != "fixup_queued"
    assert outcome["status"] != "issues_noted"
    events = [e["type"] for e in store.events(job_id)]
    assert "AI_REVIEW_FINDINGS" not in events
    assert events.count("AI_REVIEW_WEAK") == 2
