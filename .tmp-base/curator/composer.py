"""The composer: brief contract and send-back history.

Phase 1 provides the brief contract, its validation, and the artifact hashing
the supervisor already needs. Phase and review-gate generation arrives with the
composer phase (docs/MODEL_CURATOR.md section 10) and is not faked here.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# The generated brief contract (section 10.2). A missing field is rejected.
REQUIRED_FIELDS = (
    "title",
    "branch",
    "worktree",
    "request_verbatim",
    "existing",
    "fixes",
    "tests_first",
    "verification_commands",
    "commit_message",
    "author",
    "no_push",
    "report_requirements",
    "context_watermark",
)

COMPOSER_VERSION = 1


@dataclass
class BriefContract:
    """The exact structure a generated brief must carry."""

    title: str = ""
    branch: str = ""
    worktree: str = ""
    request_verbatim: str = ""
    existing: str = ""
    fixes: list[str] = field(default_factory=list)
    tests_first: str = ""
    verification_commands: list[str] = field(default_factory=list)
    commit_message: str = ""
    author: str = ""
    no_push: bool = True
    report_requirements: list[str] = field(default_factory=list)
    context_watermark: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "branch": self.branch,
            "worktree": self.worktree,
            "request_verbatim": self.request_verbatim,
            "existing": self.existing,
            "fixes": list(self.fixes),
            "tests_first": self.tests_first,
            "verification_commands": list(self.verification_commands),
            "commit_message": self.commit_message,
            "author": self.author,
            "no_push": self.no_push,
            "report_requirements": list(self.report_requirements),
            "context_watermark": self.context_watermark,
        }


def validate_brief(contract: BriefContract) -> list[str]:
    """Reject a brief missing any required field or violating its contract."""
    problems: list[str] = []
    for name in REQUIRED_FIELDS:
        value = getattr(contract, name, None)
        if value is None or value == "" or value == []:
            problems.append(f"missing required field: {name}")
    if not contract.no_push:
        problems.append("brief must instruct the worker not to push")
    if not contract.verification_commands:
        problems.append("brief must name exact foreground verification commands")
    if not contract.report_requirements:
        problems.append("brief must require a structured worker report")
    return problems


def brief_sha(text: str) -> str:
    """Content hash for a brief file, referenced by the job row."""
    return hashlib.sha256((text or "").encode()).hexdigest()


def read_brief(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8")


def render_brief(contract: BriefContract) -> str:
    """Render a validated contract into the brief text the worker reads."""
    problems = validate_brief(contract)
    if problems:
        raise ValueError("; ".join(problems))
    lines = [f"# {contract.title}", "", f"Branch: {contract.branch}", f"Worktree: {contract.worktree}", ""]
    lines += ["## Request (verbatim)", contract.request_verbatim, ""]
    lines += ["## What exists", contract.existing, ""]
    lines += ["## Fixes"] + [f"{index}. {item}" for index, item in enumerate(contract.fixes, start=1)]
    lines += ["", "## Tests to add first", contract.tests_first, ""]
    lines += ["## Exact verification commands"]
    lines += [f"- {command}" for command in contract.verification_commands]
    lines += [
        "",
        "## Commit and report",
        f"Author: {contract.author}",
        f"Commit message: {contract.commit_message}",
        "Do NOT push.",
        "Report test counts, commit SHA, remaining issues, and any background processes.",
        f"Context watermark: {contract.context_watermark}",
    ]
    return "\n".join(lines) + "\n"


def generate_brief(*_args: Any, **_kwargs: Any) -> BriefContract:
    """Phase 2 work: diagnosis, phase splitting, and brief generation.

    Phase 1 deliberately does not fake this: a caller receives the contract
    types and validation needed by the supervisor today.
    """
    raise NotImplementedError("composer brief generation is phase 2 (docs/MODEL_CURATOR.md section 10)")


def send_back_note(job_id: str, findings: list[str], failing_tests: list[str] | None = None) -> dict[str, Any]:
    """A send-back appends to the same job history; it never restarts."""
    return {
        "job_id": job_id,
        "type": "resume_notes",
        "findings": list(findings),
        "failing_tests": list(failing_tests or []),
    }
