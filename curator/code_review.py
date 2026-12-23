"""Git diff parsing and code review utilities for the curator.

Read-only git operations using argument lists (never shell=True). The module
provides diff parsing, hunk extraction, and context line expansion for the
human code review API.
"""

from __future__ import annotations

import re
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
    status: str  # added, modified, deleted, renamed, binary
    old_path: str | None
    new_path: str | None
    hunks: list[Hunk]
    binary: bool = False


@dataclass(slots=True)
class DiffResult:
    """Complete diff between two commits."""
    base_sha: str
    head_sha: str
    files: list[FileDiff]


HEX_SHA_RE = re.compile(r"^[0-9a-f]{40}$")


def validate_hex_sha(sha: str, name: str = "SHA") -> None:
    """Validate that a string is a hex SHA-1 (40 chars)."""
    if not isinstance(sha, str) or not HEX_SHA_RE.match(sha):
        raise ValueError(f"{name} must be a 40-character hex SHA")


def _run_git_bytes(cwd: str | Path, *args: str, timeout: float = 30.0) -> bytes:
    """Run git and return stdout bytes, or empty bytes on failure."""
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            capture_output=True,
            timeout=timeout,
        )
        if result.returncode == 0:
            return result.stdout
    except (OSError, subprocess.SubprocessError):
        pass
    return b""


def _run_git(cwd: str | Path, *args: str, timeout: float = 30.0) -> str:
    """Run a read-only git command, returning stdout or empty string on failure.

    Uses argument lists only, never shell=True. Timeout bounds the call.
    """
    raw = _run_git_bytes(cwd, *args, timeout=timeout)
    if not raw:
        return ""
    return raw.decode("utf-8", errors="replace")


def run_git_status(cwd: str | Path, *args: str, timeout: float = 30.0) -> tuple[int, str, str]:
    """Run git and return (returncode, stdout, stderr), using no shell."""
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return result.returncode, result.stdout, result.stderr
    except (OSError, subprocess.SubprocessError) as exc:
        return 1, "", str(exc)


def _unquote_path(value: str) -> str:
    """Best-effort decode of git's C-quoted path form."""
    value = value.strip()
    if len(value) >= 2 and value.startswith('"') and value.endswith('"'):
        inner = value[1:-1]
        # Git uses C escapes; decode the common ones without executing code.
        try:
            return bytes(inner, "utf-8").decode("unicode_escape")
        except (UnicodeDecodeError, ValueError):
            return inner
    return value


def _strip_diff_prefix(value: str, prefix: str) -> str:
    value = _unquote_path(value)
    if value.startswith(prefix):
        return value[len(prefix):]
    return value


def _header_paths(rest: str) -> tuple[str | None, str | None]:
    """Parse paths from the remainder of a ``diff --git`` line.

    Git's header is ambiguous for paths containing `` b/``. Prefer the
    unambiguous same-path form; extended headers override this anyway.
    """
    if rest.startswith('"'):
        # Quoted paths: find the closing quote and the separator.
        end = 1
        while end < len(rest):
            if rest[end] == '"' and rest[end - 1] != "\\":
                break
            end += 1
        left = _unquote_path(rest[:end + 1])
        right_raw = rest[end + 1:].strip()
        right = _unquote_path(right_raw)
        if left.startswith("a/"):
            left = left[2:]
        if right.startswith("b/"):
            right = right[2:]
        return left, right

    candidates: list[tuple[str, str]] = []
    start = 0
    while True:
        idx = rest.find(" b/", start)
        if idx == -1:
            break
        left = rest[:idx]
        right = rest[idx + 1:]
        if left.startswith("a/") and right.startswith("b/"):
            candidates.append((left[2:], right[2:]))
        start = idx + 1
    if not candidates:
        return None, None
    for old, new in candidates:
        if old == new:
            return old, new
    return candidates[-1]


def _parse_hunk(header: str, lines: list[str]) -> Hunk | None:
    """Parse a single hunk header and its lines."""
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


def _parse_unified_diff(diff_text: str) -> list[FileDiff]:
    """Parse unified diff output into FileDiff objects.

    Handles paths with spaces, renames, added/deleted files, binary files
    (both ``Binary files ... differ`` and ``GIT binary patch``), and hunks.
    """
    files: list[FileDiff] = []
    lines = diff_text.splitlines()
    starts = [idx for idx, line in enumerate(lines) if line.startswith("diff --git ")]
    for pos, start in enumerate(starts):
        end = starts[pos + 1] if pos + 1 < len(starts) else len(lines)
        block = lines[start:end]
        old_path, new_path = _header_paths(block[0][len("diff --git "):])
        status = "modified"
        binary = False
        j = 1
        while j < len(block) and not block[j].startswith("@@"):
            line = block[j]
            if line.startswith("new file mode"):
                status = "added"
            elif line.startswith("deleted file mode"):
                status = "deleted"
            elif line.startswith("rename from "):
                old_path = _unquote_path(line[len("rename from "):])
                status = "renamed"
            elif line.startswith("rename to "):
                new_path = _unquote_path(line[len("rename to "):])
                status = "renamed"
            elif line.startswith("copy from "):
                old_path = _unquote_path(line[len("copy from "):])
            elif line.startswith("copy to "):
                new_path = _unquote_path(line[len("copy to "):])
                status = "added"
            elif line.startswith("--- "):
                value = line[4:].strip()
                if value != "/dev/null":
                    old_path = _strip_diff_prefix(value, "a/")
            elif line.startswith("+++ "):
                value = line[4:].strip()
                if value != "/dev/null":
                    new_path = _strip_diff_prefix(value, "b/")
            elif (
                line.startswith("Binary files ")
                or line.startswith("Binary file ")
                or line == "GIT binary patch"
            ):
                binary = True
            j += 1

        hunks: list[Hunk] = []
        if not binary:
            while j < len(block) and block[j].startswith("@@"):
                hunk_header = block[j]
                j += 1
                hunk_lines: list[str] = []
                while j < len(block) and not block[j].startswith("@@"):
                    hunk_lines.append(block[j])
                    j += 1
                hunk = _parse_hunk(hunk_header, hunk_lines)
                if hunk:
                    hunks.append(hunk)
        if binary:
            status = "binary"
            hunks = []

        if old_path is None and new_path is None:
            continue
        path = new_path if new_path is not None else (old_path or "")
        files.append(FileDiff(
            path=path,
            status=status,
            old_path=old_path if status == "renamed" else None,
            new_path=new_path if status in ("added", "renamed") else None,
            hunks=hunks,
            binary=binary,
        ))
    return files


def _parse_numstat_binary_paths(output: bytes) -> set[str]:
    """Return paths whose numstat additions/deletions are '-' (binary)."""
    if not output:
        return set()
    tokens = output.split(b"\0")
    binary: set[str] = set()
    idx = 0
    while idx < len(tokens):
        token = tokens[idx]
        idx += 1
        if not token:
            continue
        parts = token.split(b"\t", 2)
        if len(parts) < 3:
            continue
        added, deleted, path_raw = parts
        path_text = path_raw.decode("utf-8", errors="surrogateescape")
        if path_text == "":
            # Rename/copy entry: old path and new path follow as separate tokens.
            old = tokens[idx].decode("utf-8", errors="surrogateescape") if idx < len(tokens) else ""
            idx += 1
            new = tokens[idx].decode("utf-8", errors="surrogateescape") if idx < len(tokens) else ""
            idx += 1
            path_text = new or old
        if added == b"-" and deleted == b"-" and path_text:
            binary.add(path_text)
    return binary


def _binary_paths(
    git_dir: str,
    base_sha: str,
    head_sha: str,
    *,
    file_path: str | None = None,
    timeout: float = 30.0,
) -> set[str]:
    args = ["diff", "--numstat", "-z", "-M", base_sha, head_sha]
    if file_path is not None:
        args.extend(["--", file_path])
    raw = _run_git_bytes(git_dir, *args, timeout=timeout)
    return _parse_numstat_binary_paths(raw)


def get_diff(
    worktree: str,
    base_sha: str,
    head_sha: str,
    *,
    repo_dir: str | None = None,
    timeout: float = 30.0,
    context_lines: int = 3,
) -> DiffResult:
    """Get the diff between base_sha and head_sha.

    Uses ``git diff --no-color --no-ext-diff --no-textconv -M`` with argument
    lists. The effective git directory is the worktree when it contains .git,
    otherwise repo_dir.
    """
    validate_hex_sha(base_sha, "base_sha")
    validate_hex_sha(head_sha, "head_sha")

    git_dir = _git_dir_for(worktree, repo_dir)
    if git_dir is None:
        return DiffResult(base_sha=base_sha, head_sha=head_sha, files=[])

    context = max(0, min(1000, int(context_lines)))
    diff_text = _run_git(
        git_dir,
        "diff",
        "--no-color",
        "--no-ext-diff",
        "--no-textconv",
        "-M",
        f"-U{context}",
        base_sha,
        head_sha,
        "--",
        timeout=timeout,
    )
    files = _parse_unified_diff(diff_text)
    binary_paths = _binary_paths(git_dir, base_sha, head_sha, timeout=timeout)
    if binary_paths:
        for f in files:
            names = {f.path, f.old_path, f.new_path}
            if names & binary_paths:
                f.binary = True
                f.status = "binary"
                f.hunks = []
    return DiffResult(base_sha=base_sha, head_sha=head_sha, files=files)


def get_file_diff(
    worktree: str,
    base_sha: str,
    head_sha: str,
    file_path: str,
    *,
    repo_dir: str | None = None,
    timeout: float = 30.0,
    context_lines: int = 3,
) -> FileDiff | None:
    """Get the diff for a single file between base_sha and head_sha."""
    validate_hex_sha(base_sha, "base_sha")
    validate_hex_sha(head_sha, "head_sha")

    git_dir = _git_dir_for(worktree, repo_dir)
    if git_dir is None:
        return None

    context = max(0, min(1000, int(context_lines)))
    diff_text = _run_git(
        git_dir,
        "diff",
        "--no-color",
        "--no-ext-diff",
        "--no-textconv",
        "-M",
        f"-U{context}",
        base_sha,
        head_sha,
        "--",
        file_path,
        timeout=timeout,
    )
    files = _parse_unified_diff(diff_text)
    for f in files:
        if f.path == file_path or f.old_path == file_path or f.new_path == file_path:
            if not f.binary and file_path in _binary_paths(
                git_dir, base_sha, head_sha, file_path=file_path, timeout=timeout
            ):
                f.binary = True
                f.status = "binary"
                f.hunks = []
            return f
    return None


def get_file_bytes(
    worktree: str,
    commit_sha: str,
    file_path: str,
    *,
    repo_dir: str | None = None,
    timeout: float = 30.0,
) -> bytes | None:
    """Get raw bytes for a tracked file at a commit, or None if absent."""
    validate_hex_sha(commit_sha, "commit_sha")
    if not file_path or file_path.startswith("/") or ".." in Path(file_path).parts:
        return None
    git_dir = _git_dir_for(worktree, repo_dir)
    if git_dir is None:
        return None
    listing = _run_git(git_dir, "ls-tree", "-r", commit_sha, "--", file_path, timeout=timeout)
    if not listing.strip():
        return None
    try:
        result = subprocess.run(
            ["git", "show", "--no-textconv", f"{commit_sha}:{file_path}"],
            cwd=git_dir,
            capture_output=True,
            timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return result.stdout


def get_file_content(
    worktree: str,
    commit_sha: str,
    file_path: str,
    *,
    repo_dir: str | None = None,
    timeout: float = 30.0,
) -> str | None:
    """Get UTF-8 text content of a file at a commit, or None if absent/binary."""
    raw = get_file_bytes(
        worktree, commit_sha, file_path, repo_dir=repo_dir, timeout=timeout
    )
    if raw is None:
        return None
    return raw.decode("utf-8")


def expand_context_lines(
    worktree: str,
    base_sha: str,
    head_sha: str,
    file_path: str,
    side: str,
    start: int,
    end: int,
    *,
    context_lines: int = 3,
    repo_dir: str | None = None,
    timeout: float = 30.0,
) -> dict[str, Any]:
    """Expand context around a line range in the old or new file, max 200 lines."""
    validate_hex_sha(base_sha, "base_sha")
    validate_hex_sha(head_sha, "head_sha")
    if side not in ("old", "new"):
        raise ValueError("side must be 'old' or 'new'")
    if start < 1 or end < start:
        raise ValueError("invalid line range")
    if end - start + 1 > 200:
        raise ValueError("range exceeds 200 lines")

    commit_sha = base_sha if side == "old" else head_sha
    content = get_file_content(worktree, commit_sha, file_path, repo_dir=repo_dir, timeout=timeout)
    if content is None:
        return {"lines": []}

    lines = content.splitlines()
    start_idx = max(0, start - 1)
    end_idx = min(len(lines), end)
    start_idx = max(0, start_idx - context_lines)
    end_idx = min(len(lines), end_idx + context_lines)
    result_lines = []
    for i in range(start_idx, min(end_idx, start_idx + 200)):
        result_lines.append({"n": i + 1, "text": lines[i]})
    return {"lines": result_lines}


def _git_dir_for(worktree: str, repo_dir: str | None) -> str | None:
    """The effective git directory: worktree when it is a git dir, else repo_dir."""
    if worktree:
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
    validate_hex_sha(base_sha, "base_sha")
    validate_hex_sha(head_sha, "head_sha")

    git_dir = _git_dir_for(worktree, repo_dir)
    if git_dir is None:
        return []

    raw = _run_git_bytes(
        git_dir,
        "diff",
        "--name-status",
        "-z",
        "-M",
        base_sha,
        head_sha,
        timeout=timeout,
    )
    if not raw:
        return []
    tokens = raw.decode("utf-8", errors="surrogateescape").split("\0")
    paths: list[str] = []
    idx = 0
    while idx < len(tokens):
        status = tokens[idx]
        idx += 1
        if not status:
            continue
        if status[0] in ("R", "C"):
            if idx + 1 < len(tokens):
                old = tokens[idx]
                new = tokens[idx + 1]
                idx += 2
                for p in (old, new):
                    if p and p not in paths:
                        paths.append(p)
            else:
                idx = len(tokens)
        else:
            if idx < len(tokens):
                path = tokens[idx]
                idx += 1
                if path and path not in paths:
                    paths.append(path)
    return paths


def get_commit_sha(worktree: str, ref: str = "HEAD", *, repo_dir: str | None = None) -> str | None:
    """Get the full SHA for a ref (e.g., HEAD, branch name)."""
    git_dir = _git_dir_for(worktree, repo_dir)
    if git_dir is None:
        return None
    output = _run_git(git_dir, "rev-parse", "--verify", ref, timeout=10.0)
    sha = output.strip()
    if sha and HEX_SHA_RE.match(sha):
        return sha
    return None


def is_ancestor(
    worktree: str,
    ancestor_sha: str,
    descendant_sha: str,
    *,
    repo_dir: str | None = None,
    timeout: float = 30.0,
) -> bool:
    """True when ancestor_sha is an ancestor of (or equal to) descendant_sha."""
    validate_hex_sha(ancestor_sha, "ancestor_sha")
    validate_hex_sha(descendant_sha, "descendant_sha")
    git_dir = _git_dir_for(worktree, repo_dir)
    if git_dir is None:
        return False
    rc, _out, _err = run_git_status(
        git_dir, "merge-base", "--is-ancestor", ancestor_sha, descendant_sha, timeout=timeout
    )
    return rc == 0


def get_merge_base(
    worktree: str,
    first_ref: str,
    second_ref: str,
    *,
    repo_dir: str | None = None,
    timeout: float = 30.0,
) -> str | None:
    """Return the merge-base commit SHA for two refs, or None."""
    git_dir = _git_dir_for(worktree, repo_dir)
    if git_dir is None:
        return None
    output = _run_git(git_dir, "merge-base", first_ref, second_ref, timeout=timeout)
    sha = output.strip()
    if sha and HEX_SHA_RE.match(sha):
        return sha
    return None


def _get_integration_branch(
    worktree: str,
    base_sha: str | None,
    *,
    repo_dir: str | None = None,
    timeout: float = 30.0,
) -> str | None:
    """Find the integration branch for diff base comparison.

    Rules (in order):
    1. origin/HEAD if it exists and contains base_sha (or no base_sha given)
    2. The current branch's upstream if it exists and is not the job's own branch
    3. Among refs/remotes/origin/* that contain base_sha and do not contain HEAD,
       the one whose merge-base with HEAD is closest to HEAD
    4. If base_sha is an ancestor of HEAD and nothing was merged in since, return
       base_sha as a pseudo-ref (caller must handle this)
    5. Last fallback: the recorded base_sha (caller must handle this)
    """
    git_dir = _git_dir_for(worktree, repo_dir)
    if git_dir is None:
        return None

    # Get current branch name and HEAD sha
    head_sha = _run_git(git_dir, "rev-parse", "--verify", "HEAD", timeout=timeout).strip()
    if not head_sha or not HEX_SHA_RE.match(head_sha):
        return None

    current_branch = _run_git(
        git_dir, "symbolic-ref", "--quiet", "--short", "HEAD", timeout=timeout
    ).strip()

    def resolve_ref(ref: str) -> str | None:
        """Resolve a ref to a SHA."""
        sha = _run_git(git_dir, "rev-parse", "--verify", ref, timeout=timeout).strip()
        if sha and HEX_SHA_RE.match(sha):
            return sha
        return None

    # Rule 1: origin/HEAD
    origin_head = _run_git(
        git_dir, "symbolic-ref", "--quiet", "refs/remotes/origin/HEAD", timeout=timeout
    ).strip()
    if origin_head:
        origin_head_sha = resolve_ref(origin_head)
        # Check if origin/HEAD contains base_sha (or no base_sha given)
        if origin_head_sha and (base_sha is None or is_ancestor(worktree, base_sha, origin_head_sha, repo_dir=repo_dir, timeout=timeout)):
            return origin_head  # Return full ref like "refs/remotes/origin/main"

    # Rule 2: Current branch's upstream
    if current_branch:
        upstream = _run_git(
            git_dir, "rev-parse", "--abbrev-ref", f"{current_branch}@{{upstream}}", timeout=timeout
        ).strip()
        if upstream and upstream != current_branch and not upstream.startswith("HEAD") and upstream.startswith("origin/"):
            # Verify it's a remote branch
            upstream_sha = resolve_ref(f"refs/remotes/{upstream}")
            if upstream_sha and (base_sha is None or is_ancestor(worktree, base_sha, upstream_sha, repo_dir=repo_dir, timeout=timeout)):
                return f"refs/remotes/{upstream}"

    # Rule 3: Find remote branches containing base_sha but not HEAD
    if base_sha:
        # Get all remote branches
        remote_branches = _run_git(
            git_dir, "for-each-ref", "--format=%(refname)", "refs/remotes/origin/", timeout=timeout
        ).strip().splitlines()
        candidates = []
        for ref in remote_branches:
            ref = ref.strip()
            if not ref:
                continue
            ref_sha = resolve_ref(ref)
            if not ref_sha:
                continue
            # Skip if this ref contains HEAD (i.e., is ancestor of HEAD or equal)
            if is_ancestor(worktree, head_sha, ref_sha, repo_dir=repo_dir, timeout=timeout):
                continue
            # Check if it contains base_sha
            if is_ancestor(worktree, base_sha, ref_sha, repo_dir=repo_dir, timeout=timeout):
                # Find merge-base with HEAD
                merge_base = get_merge_base(worktree, head_sha, ref_sha, repo_dir=repo_dir, timeout=timeout)
                if merge_base:
                    # Distance from merge-base to HEAD (fewer commits = closer)
                    # We use rev-list count as a proxy
                    dist_output = _run_git(
                        git_dir, "rev-list", "--count", f"{merge_base}..{head_sha}", timeout=timeout
                    ).strip()
                    try:
                        dist = int(dist_output)
                    except ValueError:
                        dist = 10**9
                    candidates.append((dist, ref))
        if candidates:
            candidates.sort(key=lambda x: x[0])
            return candidates[0][1]

    # Rule 4 & 5: Caller handles base_sha fallback
    return None


def _git_fn(git_dir: str, timeout: float):
    """Adapt this module's git runner to the callable used by own_changes."""

    def git(*args: str) -> str | None:
        out = _run_git(git_dir, *args, timeout=timeout)
        value = out.strip()
        return value if value else None

    return git


def _upstream_ref(
    git_dir: str,
    head_sha: str,
    *,
    timeout: float = 30.0,
) -> str | None:
    """The remote-tracking branch this work is meant for, or None.

    Reuses the upstream resolution used elsewhere in curator so branch names and
    repository layout are not duplicated here.
    """
    from .own_changes import upstream_branch

    return upstream_branch(_git_fn(git_dir, timeout), head_sha)


#: Cache of resolved bases, keyed by (head sha, upstream sha) as the brief asks.
_BASE_CACHE: dict[tuple[str, str], tuple[str | None, str]] = {}


def review_base(
    worktree: str,
    head_sha: str,
    job_base_sha: str | None,
    *,
    repo_dir: str | None = None,
    timeout: float = 30.0,
) -> tuple[str | None, str]:
    """The commit to compare a job's head with, and how it was found.

    Returns ``(base, base_kind)`` where ``base_kind`` is ``"upstream"`` when the
    merge-base with the upstream branch was used, else ``"job_start"`` for the
    commit the job started from.
    """
    validate_hex_sha(head_sha, "head_sha")
    git_dir = _git_dir_for(worktree, repo_dir)
    if git_dir is None:
        return (job_base_sha, "job_start")

    upstream = _upstream_ref(git_dir, head_sha, timeout=timeout)
    upstream_sha = ""
    if upstream:
        upstream_sha = _run_git(
            git_dir, "rev-parse", "--verify", "--quiet", f"{upstream}^{{commit}}", timeout=timeout
        ).strip()
        if not HEX_SHA_RE.match(upstream_sha):
            upstream_sha = ""

    key = (head_sha, upstream_sha)
    cached = _BASE_CACHE.get(key)
    if cached is not None and (
        cached[1] == "upstream" or (not upstream_sha and cached[0] == job_base_sha)
    ):
        # The cached upstream result is independent of job_base_sha. A cached
        # job_start fallback is only safe when no upstream was found.
        return cached

    if upstream_sha:
        merged = get_merge_base(
            worktree, head_sha, upstream_sha, repo_dir=repo_dir, timeout=timeout
        )
        if merged:
            result: tuple[str | None, str] = (merged, "upstream")
            _BASE_CACHE[key] = result
            return result

    result = (job_base_sha, "job_start")
    if not upstream_sha:
        _BASE_CACHE[key] = result
    return result


_COUNTS_CACHE: dict[tuple[str, str], dict[str, Any]] = {}


def diff_counts(
    worktree: str,
    base_sha: str,
    head_sha: str,
    *,
    repo_dir: str | None = None,
    timeout: float = 30.0,
) -> dict[str, int]:
    """Count changed files/additions/deletions for a resolved diff range.

    Cached by (base_sha, head_sha) so list and diff agree and stay fast.
    """
    validate_hex_sha(base_sha, "base_sha")
    validate_hex_sha(head_sha, "head_sha")
    key = (base_sha, head_sha)
    cached = _COUNTS_CACHE.get(key)
    if cached is not None:
        return dict(cached)
    diff = get_diff(worktree, base_sha, head_sha, repo_dir=repo_dir, timeout=timeout)
    additions = deletions = binary_files = 0
    for file_diff in diff.files:
        if file_diff.binary or file_diff.status == "binary":
            binary_files += 1
            continue
        for hunk in file_diff.hunks:
            for line in hunk.lines:
                if line.startswith("+"):
                    additions += 1
                elif line.startswith("-"):
                    deletions += 1
    result = {
        "files_changed": len(diff.files),
        "additions": additions,
        "deletions": deletions,
        "binary_files": binary_files,
    }
    _COUNTS_CACHE[key] = dict(result)
    return result


def clear_base_cache() -> None:
    """Forget resolved bases (used by tests and when a branch moves)."""
    _BASE_CACHE.clear()
    _COUNTS_CACHE.clear()


def get_default_branch(
    worktree: str,
    *,
    repo_dir: str | None = None,
    timeout: float = 10.0,
) -> str | None:
    """Legacy wrapper for backward compatibility.

    Returns the short name of the integration branch (e.g., "main") for display.
    The actual diff logic should use _get_integration_branch which returns the
    full remote-tracking ref (refs/remotes/origin/...).
    """
    git_dir = _git_dir_for(worktree, repo_dir)
    if git_dir is None:
        return None
    output = _run_git(
        git_dir, "symbolic-ref", "--quiet", "--short", "refs/remotes/origin/HEAD", timeout=timeout
    ).strip()
    if output:
        return output.split("/", 1)[1] if output.startswith("origin/") else output
    for candidate in ("main", "master", "trunk", "develop"):
        rc, _out, _err = run_git_status(
            git_dir, "rev-parse", "--verify", "--quiet", f"refs/heads/{candidate}", timeout=timeout
        )
        if rc == 0:
            return candidate
    return None
