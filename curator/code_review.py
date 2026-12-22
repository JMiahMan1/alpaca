"""Git diff parsing and code review utilities for the curator.

Read-only git operations using argument lists (never shell=True). The module
provides diff parsing, hunk extraction, and context line expansion for the
human code review API.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class Hunk:
    """A single unified diff hunk."""
    old_start: int
    old_count: int
    new_start: int
    new_count: int
    lines: list[str]


@dataclass(slots=True)
class FileDiff:
    """Diff for a single file."""
    path: str
    status: str  # added, modified, deleted, renamed
    old_path: str | None
    new_path: str | None
    hunks: list[Hunk]


@dataclass(slots=True)
class DiffResult:
    """Complete diff between two commits."""
    base_sha: str
    head_sha: str
    files: list[FileDiff]


def _run_git(cwd: str | Path, *args: str, timeout: float = 30.0) -> str:
    """Run a read-only git command, returning stdout or empty string on failure.

    Uses argument lists only, never shell=True. Timeout bounds the call.
    """
    cwd_str = str(cwd)
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=cwd_str,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if result.returncode == 0:
            return result.stdout
    except (OSError, subprocess.SubprocessError):
        pass
    return ""


def _parse_unified_diff(diff_text: str) -> list[FileDiff]:
    """Parse unified diff output into FileDiff objects."""
    files: list[FileDiff] = []
    lines = diff_text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("diff --git "):
            # Parse the diff header
            parts = line.split()
            if len(parts) >= 4:
                old_path = parts[2][2:] if parts[2].startswith("a/") else parts[2]
                new_path = parts[3][2:] if parts[3].startswith("b/") else parts[3]
            else:
                old_path = new_path = ""

            # Check for status lines before the hunk
            status = "modified"
            i += 1
            while i < len(lines) and not lines[i].startswith("@@"):
                if lines[i].startswith("new file mode"):
                    status = "added"
                elif lines[i].startswith("deleted file mode"):
                    status = "deleted"
                elif lines[i].startswith("rename from"):
                    status = "renamed"
                elif lines[i].startswith("rename to"):
                    # For rename, the new_path from the diff header is the destination
                    pass
                elif lines[i].startswith("similarity index"):
                    pass
                i += 1

            hunks: list[Hunk] = []
            while i < len(lines) and lines[i].startswith("@@"):
                hunk_header = lines[i]
                i += 1
                hunk_lines = []
                while i < len(lines) and not lines[i].startswith("@@") and not lines[i].startswith("diff --git"):
                    hunk_lines.append(lines[i])
                    i += 1
                hunk = _parse_hunk(hunk_header, hunk_lines)
                if hunk:
                    hunks.append(hunk)

            files.append(FileDiff(
                path=new_path or old_path,
                status=status,
                old_path=old_path if status == "renamed" else None,
                new_path=new_path if status in ("added", "renamed") else None,
                hunks=hunks,
            ))
        else:
            i += 1
    return files


def _parse_hunk(header: str, lines: list[str]) -> Hunk | None:
    """Parse a single hunk header and its lines.

    Header format: @@ -old_start,old_count +new_start,new_count @@
    """
    import re
    match = re.match(r"^@@ -(\d+),?(\d*) \+(\d+),?(\d*) @@", header)
    if not match:
        return None
    old_start = int(match.group(1))
    old_count = int(match.group(2)) if match.group(2) else 1
    new_start = int(match.group(3))
    new_count = int(match.group(4)) if match.group(4) else 1
    return Hunk(
        old_start=old_start,
        old_count=old_count,
        new_start=new_start,
        new_count=new_count,
        lines=lines,
    )


def get_diff(
    worktree: str,
    base_sha: str,
    head_sha: str,
    *,
    repo_dir: str | None = None,
    timeout: float = 30.0,
) -> DiffResult:
    """Get the diff between base_sha and head_sha.

    Uses ``git diff --no-color --no-ext-diff --no-textconv -M`` with argument
    lists. The effective git directory is the worktree when it contains .git,
    otherwise repo_dir.
    """
    git_dir = _git_dir_for(worktree, repo_dir)
    if git_dir is None:
        return DiffResult(base_sha=base_sha, head_sha=head_sha, files=[])

    diff_text = _run_git(
        git_dir,
        "diff",
        "--no-color",
        "--no-ext-diff",
        "--no-textconv",
        "-M",
        base_sha,
        head_sha,
        timeout=timeout,
    )
    files = _parse_unified_diff(diff_text)
    return DiffResult(base_sha=base_sha, head_sha=head_sha, files=files)


def get_file_diff(
    worktree: str,
    base_sha: str,
    head_sha: str,
    file_path: str,
    *,
    repo_dir: str | None = None,
    timeout: float = 30.0,
) -> FileDiff | None:
    """Get the diff for a single file between base_sha and head_sha."""
    git_dir = _git_dir_for(worktree, repo_dir)
    if git_dir is None:
        return None

    diff_text = _run_git(
        git_dir,
        "diff",
        "--no-color",
        "--no-ext-diff",
        "--no-textconv",
        "-M",
        base_sha,
        head_sha,
        "--",
        file_path,
        timeout=timeout,
    )
    files = _parse_unified_diff(diff_text)
    for f in files:
        if f.path == file_path or f.old_path == file_path or f.new_path == file_path:
            return f
    return None


def get_file_content(
    worktree: str,
    commit_sha: str,
    file_path: str,
    *,
    repo_dir: str | None = None,
    timeout: float = 30.0,
) -> str | None:
    """Get the content of a file at a specific commit.

    Returns None if the file doesn't exist at that commit.
    """
    git_dir = _git_dir_for(worktree, repo_dir)
    if git_dir is None:
        return None

    content = _run_git(
        git_dir,
        "show",
        f"{commit_sha}:{file_path}",
        timeout=timeout,
    )
    if content == "" and _run_git(git_dir, "ls-tree", "-r", commit_sha, "--", file_path, timeout=timeout).strip() == "":
        return None
    return content


def expand_context_lines(
    worktree: str,
    base_sha: str,
    head_sha: str,
    file_path: str,
    new_start: int,
    new_end: int,
    *,
    context_lines: int = 3,
    repo_dir: str | None = None,
    timeout: float = 30.0,
) -> dict[str, Any]:
    """Expand context around a hunk range in the new file.

    Returns dict with old/new line ranges and the expanded content lines.
    """
    file_diff = get_file_diff(worktree, base_sha, head_sha, file_path, repo_dir=repo_dir, timeout=timeout)
    if file_diff is None:
        return {"old_start": 0, "old_end": 0, "new_start": 0, "new_end": 0, "lines": []}

    # Find the hunk that contains new_start..new_end
    for hunk in file_diff.hunks:
        if hunk.new_start <= new_end and hunk.new_start + hunk.new_count - 1 >= new_start:
            # Found the hunk, expand context around it
            lines = hunk.lines
            # Calculate line numbers in the hunk
            hunk_new_start = hunk.new_start

            # Expand context within the hunk
            start_idx = max(0, new_start - hunk_new_start - context_lines)
            end_idx = min(len(lines), new_end - hunk_new_start + 1 + context_lines)

            expanded = lines[start_idx:end_idx]
            return {
                "old_start": hunk.old_start + start_idx,
                "old_end": hunk.old_start + end_idx - 1,
                "new_start": hunk_new_start + start_idx,
                "new_end": hunk_new_start + end_idx - 1,
                "lines": expanded,
            }

    return {"old_start": 0, "old_end": 0, "new_start": 0, "new_end": 0, "lines": []}


def _git_dir_for(worktree: str, repo_dir: str | None) -> str | None:
    """The effective git directory: the worktree if it is a git dir, else repo_dir."""
    wt = Path(worktree)
    if wt.is_dir() and (wt / ".git").exists():
        return str(wt)
    if repo_dir:
        rd = Path(repo_dir)
        if rd.is_dir() and (rd / ".git").exists():
            return str(rd)
    return repo_dir


def list_changed_files(
    worktree: str,
    base_sha: str,
    head_sha: str,
    *,
    repo_dir: str | None = None,
    timeout: float = 30.0,
) -> list[str]:
    """List all file paths changed between base_sha and head_sha."""
    git_dir = _git_dir_for(worktree, repo_dir)
    if git_dir is None:
        return []

    output = _run_git(
        git_dir,
        "diff",
        "--name-only",
        base_sha,
        head_sha,
        timeout=timeout,
    )
    return [line.strip() for line in output.splitlines() if line.strip()]


def get_commit_sha(worktree: str, ref: str = "HEAD", *, repo_dir: str | None = None) -> str | None:
    """Get the full SHA for a ref (e.g., HEAD, branch name)."""
    git_dir = _git_dir_for(worktree, repo_dir)
    if git_dir is None:
        return None
    output = _run_git(git_dir, "rev-parse", ref, timeout=10.0)
    return output.strip() or None
