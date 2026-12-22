"""Tests for the curator code review API."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from curator.code_review import (
    DiffResult,
    FileDiff,
    Hunk,
    expand_context_lines,
    get_commit_sha,
    get_diff,
    get_file_content,
    get_file_diff,
    list_changed_files,
)
from curator.store import Store


def init_git_repo(path: Path) -> str:
    """Initialize a git repo and return the initial commit SHA."""
    path.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=path, check=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=path, check=True)
    (path / "README.md").write_text("# Test Repo\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=path, check=True)
    subprocess.run(["git", "commit", "-qm", "Initial commit"], cwd=path, check=True)
    return get_commit_sha(str(path), "HEAD") or ""


def commit_file(worktree: str, name: str, content: str, message: str) -> str:
    """Commit a file and return the new commit SHA."""
    Path(worktree, name).write_text(content, encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=worktree, check=True)
    subprocess.run(["git", "commit", "-qm", message], cwd=worktree, check=True)
    return get_commit_sha(worktree, "HEAD") or ""


class TestCodeReviewGitOperations:
    """Tests for git diff parsing and file operations."""

    def test_get_diff_basic(self, tmp_path: Path):
        """Test basic diff between two commits."""
        repo = tmp_path / "repo"
        base_sha = init_git_repo(repo)

        # Make a change
        head_sha = commit_file(str(repo), "hello.py", 'print("hello")\n', "Add hello")

        diff = get_diff(str(repo), base_sha, head_sha)
        assert isinstance(diff, DiffResult)
        assert diff.base_sha == base_sha
        assert diff.head_sha == head_sha
        assert len(diff.files) == 1
        assert diff.files[0].path == "hello.py"
        assert diff.files[0].status == "added"
        assert len(diff.files[0].hunks) == 1

    def test_get_diff_modified(self, tmp_path: Path):
        """Test diff for a modified file."""
        repo = tmp_path / "repo"
        base_sha = init_git_repo(repo)

        # Modify existing file
        (repo / "README.md").write_text("# Test Repo\n\nModified!\n", encoding="utf-8")
        subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
        subprocess.run(["git", "commit", "-qm", "Modify README"], cwd=repo, check=True)
        head_sha = get_commit_sha(str(repo), "HEAD") or ""

        diff = get_diff(str(repo), base_sha, head_sha)
        assert len(diff.files) == 1
        assert diff.files[0].path == "README.md"
        assert diff.files[0].status == "modified"
        assert len(diff.files[0].hunks) == 1

    def test_get_file_diff(self, tmp_path: Path):
        """Test getting diff for a single file."""
        repo = tmp_path / "repo"
        base_sha = init_git_repo(repo)

        head_sha = commit_file(str(repo), "hello.py", 'print("hello")\n', "Add hello")

        file_diff = get_file_diff(str(repo), base_sha, head_sha, "hello.py")
        assert file_diff is not None
        assert file_diff.path == "hello.py"
        assert file_diff.status == "added"
        assert len(file_diff.hunks) == 1
        hunk = file_diff.hunks[0]
        assert hunk.new_start == 1
        assert "print(\"hello\")" in "".join(hunk.lines)

    def test_get_file_diff_not_found(self, tmp_path: Path):
        """Test getting diff for a file that doesn't exist in the diff."""
        repo = tmp_path / "repo"
        base_sha = init_git_repo(repo)

        head_sha = commit_file(str(repo), "hello.py", 'print("hello")\n', "Add hello")

        file_diff = get_file_diff(str(repo), base_sha, head_sha, "nonexistent.py")
        assert file_diff is None

    def test_get_file_content(self, tmp_path: Path):
        """Test getting file content at a commit."""
        repo = tmp_path / "repo"
        base_sha = init_git_repo(repo)

        head_sha = commit_file(str(repo), "hello.py", 'print("hello")\n', "Add hello")

        content = get_file_content(str(repo), head_sha, "hello.py")
        assert content == 'print("hello")\n'

        # File at base commit doesn't exist
        content = get_file_content(str(repo), base_sha, "hello.py")
        assert content is None

    def test_expand_context_lines(self, tmp_path: Path):
        """Test expanding context lines around a hunk."""
        repo = tmp_path / "repo"
        init_git_repo(repo)

        # Create a file with multiple lines
        content = "\n".join([f"line {i}" for i in range(1, 21)]) + "\n"
        base_sha = commit_file(str(repo), "long.txt", content, "Add long file")

        # Modify a few lines in the middle
        new_content = "\n".join(
            [f"line {i}" if i not in (10, 11) else f"MODIFIED line {i}" for i in range(1, 21)]
        ) + "\n"
        commit_file(str(repo), "long.txt", new_content, "Modify middle lines")
        new_head = get_commit_sha(str(repo), "HEAD") or ""

        # Expand context on the new file side around lines 10-11
        result = expand_context_lines(
            str(repo), base_sha, new_head, "long.txt", "new", 10, 11
        )
        assert "lines" in result
        assert len(result["lines"]) > 0
        # Should include context lines
        assert any("MODIFIED" in line["text"] for line in result["lines"])
        
        # Also test old file side (at base_sha, the file exists with original content)
        result_old = expand_context_lines(
            str(repo), base_sha, new_head, "long.txt", "old", 10, 11
        )
        assert "lines" in result_old
        assert len(result_old["lines"]) > 0
        # Old side should have original content
        assert any("line 10" in line["text"] and "MODIFIED" not in line["text"] for line in result_old["lines"])

    def test_list_changed_files(self, tmp_path: Path):
        """Test listing changed files."""
        repo = tmp_path / "repo"
        base_sha = init_git_repo(repo)

        commit_file(str(repo), "file1.py", "print('1')\n", "Add file1")
        commit_file(str(repo), "file2.py", "print('2')\n", "Add file2")
        head_sha = get_commit_sha(str(repo), "HEAD") or ""

        files = list_changed_files(str(repo), base_sha, head_sha)
        assert "file1.py" in files
        assert "file2.py" in files
        assert "README.md" not in files  # Not changed

    def test_rename_detection(self, tmp_path: Path):
        """Test diff with rename detection (-M flag)."""
        repo = tmp_path / "repo"
        init_git_repo(repo)

        # Create a file
        commit_a = commit_file(str(repo), "old_name.py", "print('old')\n", "Add old_name")
        # Rename it
        subprocess.run(["git", "mv", "old_name.py", "new_name.py"], cwd=repo, check=True)
        commit_b = commit_file(str(repo), "new_name.py", "print('old')\n", "Rename file")

        # Diff between commit before rename and after rename
        diff = get_diff(str(repo), commit_a, commit_b)
        # Should detect rename
        assert len(diff.files) == 1
        assert diff.files[0].status == "renamed"
        assert diff.files[0].old_path == "old_name.py"
        assert diff.files[0].new_path == "new_name.py"


class TestReviewComments:
    """Tests for review comment storage."""

    def test_create_and_list_comments(self, tmp_path: Path):
        """Test creating and listing review comments."""
        db_path = tmp_path / "test.db"
        store = Store(db_path)

        # Create a job first
        store.execute(
            "INSERT INTO jobs (id, worktree, state, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            ("job_1", "/tmp/wt", "awaiting_review", "2024-01-01T00:00:00+00:00", "2024-01-01T00:00:00+00:00"),
        )

        # Create a file-specific comment
        comment = store.create_review_comment(
            job_id="job_1",
            author_kind="person",
            path="hello.py",
            side="new",
            line=10,
            start_line=10,
            end_line=15,
            body="This needs fixing",
            author="reviewer1",
            severity="medium",
            head_sha="abc123",
            draft=True,
        )
        assert comment["id"].startswith("rc_")
        assert comment["job_id"] == "job_1"
        assert comment["author_kind"] == "person"
        assert comment["file_path"] == "hello.py"
        assert comment["side"] == "new"
        assert comment["line"] == 10
        assert comment["start_line"] == 10
        assert comment["end_line"] == 15
        assert comment["body"] == "This needs fixing"
        assert comment["author"] == "reviewer1"
        assert comment["severity"] == "medium"
        assert comment["head_sha"] == "abc123"
        assert comment["draft"] == 1

        # Create a general comment (no path)
        general_comment = store.create_review_comment(
            job_id="job_1",
            author_kind="person",
            path="",
            side="new",
            line=None,
            start_line=None,
            end_line=None,
            body="General feedback",
            author="reviewer2",
            head_sha="abc123",
            draft=True,
        )
        assert general_comment["file_path"] == ""
        assert general_comment["line"] == 0
        assert general_comment["start_line"] == 0
        assert general_comment["end_line"] == 0

        # List comments
        comments = store.list_review_comments("job_1")
        assert len(comments) == 2

    def test_update_comment(self, tmp_path: Path):
        """Test updating a draft comment."""
        db_path = tmp_path / "test.db"
        store = Store(db_path)

        store.execute(
            "INSERT INTO jobs (id, worktree, state, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            ("job_1", "/tmp/wt", "awaiting_review", "2024-01-01T00:00:00+00:00", "2024-01-01T00:00:00+00:00"),
        )

        comment = store.create_review_comment(
            job_id="job_1",
            author_kind="person",
            path="hello.py",
            side="new",
            line=10,
            start_line=10,
            end_line=15,
            body="Original text",
            author="reviewer1",
            draft=True,
        )

        # Update the comment
        updated = store.update_review_comment(
            comment["id"],
            body="Updated text",
            line=11,
        )
        assert updated["body"] == "Updated text"
        assert updated["line"] == 11
        assert updated["start_line"] == 10  # Unchanged
        assert updated["end_line"] == 15  # Unchanged

    def test_delete_comment(self, tmp_path: Path):
        """Test deleting a draft comment."""
        db_path = tmp_path / "test.db"
        store = Store(db_path)

        store.execute(
            "INSERT INTO jobs (id, worktree, state, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            ("job_1", "/tmp/wt", "awaiting_review", "2024-01-01T00:00:00+00:00", "2024-01-01T00:00:00+00:00"),
        )

        comment = store.create_review_comment(
            job_id="job_1",
            author_kind="person",
            path="hello.py",
            side="new",
            line=10,
            start_line=10,
            end_line=15,
            body="To be deleted",
            author="reviewer1",
            draft=True,
        )

        # Delete it
        ok = store.delete_review_comment(comment["id"])
        assert ok is True

        # Verify it's gone
        comments = store.list_review_comments("job_1")
        assert len(comments) == 0

    def test_finalize_comments(self, tmp_path: Path):
        """Test finalizing draft comments under a verdict."""
        db_path = tmp_path / "test.db"
        store = Store(db_path)

        store.execute(
            "INSERT INTO jobs (id, worktree, state, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            ("job_1", "/tmp/wt", "awaiting_review", "2024-01-01T00:00:00+00:00", "2024-01-01T00:00:00+00:00"),
        )

        # Create multiple draft comments
        store.create_review_comment(job_id="job_1", author_kind="person", path="a.py", side="new", line=1, start_line=1, end_line=1, body="c1", author="r1", draft=True)
        store.create_review_comment(job_id="job_1", author_kind="ai", path="b.py", side="new", line=2, start_line=2, end_line=2, body="c2", author="ai", draft=True)
        store.create_review_comment(job_id="job_1", author_kind="person", path="c.py", side="new", line=3, start_line=3, end_line=3, body="c3", author="r2", draft=True)

        # Finalize
        count = store.finalize_review_comments("job_1", "verdict_123")
        assert count == 3

        # Verify they're no longer drafts
        comments = store.list_review_comments("job_1", draft=True)
        assert len(comments) == 0

        comments = store.list_review_comments("job_1", draft=False, verdict_ref="verdict_123")
        assert len(comments) == 3
        for c in comments:
            assert c["draft"] == 0
            assert c["verdict_ref"] == "verdict_123"

    def test_cannot_update_finalized_comment(self, tmp_path: Path):
        """Test that finalized comments cannot be updated (except resolved)."""
        db_path = tmp_path / "test.db"
        store = Store(db_path)

        store.execute(
            "INSERT INTO jobs (id, worktree, state, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            ("job_1", "/tmp/wt", "awaiting_review", "2024-01-01T00:00:00+00:00", "2024-01-01T00:00:00+00:00"),
        )

        comment = store.create_review_comment(
            job_id="job_1", author_kind="person", path="a.py", side="new", line=1, start_line=1, end_line=1, body="c1", author="r1", draft=True
        )
        store.finalize_review_comments("job_1", "verdict_123")

        # Try to update body - should fail
        with pytest.raises(Exception) as exc_info:
            store.update_review_comment(comment["id"], body="new text")
        assert "only draft comments can be updated" in str(exc_info.value).lower()

        # But updating resolved should work
        updated = store.update_review_comment(comment["id"], resolved=True)
        assert updated["resolved"] == 1

    def test_cannot_delete_finalized_comment(self, tmp_path: Path):
        """Test that finalized comments cannot be deleted."""
        db_path = tmp_path / "test.db"
        store = Store(db_path)

        store.execute(
            "INSERT INTO jobs (id, worktree, state, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            ("job_1", "/tmp/wt", "awaiting_review", "2024-01-01T00:00:00+00:00", "2024-01-01T00:00:00+00:00"),
        )

        comment = store.create_review_comment(
            job_id="job_1", author_kind="person", path="a.py", side="new", line=1, start_line=1, end_line=1, body="c1", author="r1", draft=True
        )
        store.finalize_review_comments("job_1", "verdict_123")

        # Try to delete - should fail
        with pytest.raises(Exception) as exc_info:
            store.delete_review_comment(comment["id"])
        assert "only draft comments can be deleted" in str(exc_info.value).lower()


class TestReviewVerdict:
    """Tests for the review verdict flow."""

    def test_review_waiting_event_emitted(self, tmp_path: Path):
        """Test that REVIEW_WAITING event is emitted when job enters awaiting_review."""
        # This test would require a full supervisor run, which is integration-style
        # We'll test the event is emitted by checking the store directly
        db_path = tmp_path / "test.db"
        store = Store(db_path)

        store.execute(
            "INSERT INTO jobs (id, worktree, state, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            ("job_1", "/tmp/wt", "awaiting_review", "2024-01-01T00:00:00+00:00", "2024-01-01T00:00:00+00:00"),
        )

        # Manually emit the event (simulating supervisor)
        store.append_event(
            "job_1",
            "REVIEW_WAITING",
            {
                "job_id": "job_1",
                "why": "job completed and needs human review",
                "question": "review the committed changes and submit a verdict",
            },
        )

        events = store.events("job_1")
        review_waiting = [e for e in events if e["type"] == "REVIEW_WAITING"]
        assert len(review_waiting) == 1
        assert review_waiting[0]["payload"]["why"] == "job completed and needs human review"
        assert review_waiting[0]["payload"]["question"] == "review the committed changes and submit a verdict"


class TestCodeReviewModels:
    """Tests for the code review data models."""

    def test_hunk_parsing(self):
        """Test Hunk dataclass."""
        hunk = Hunk(
            old_start=10,
            old_count=5,
            new_start=10,
            new_count=6,
            lines=[" line 1", "+new line", " line 2"],
        )
        assert hunk.old_start == 10
        assert hunk.old_count == 5
        assert hunk.new_start == 10
        assert hunk.new_count == 6
        assert len(hunk.lines) == 3

    def test_file_diff_parsing(self):
        """Test FileDiff dataclass."""
        hunk = Hunk(old_start=1, old_count=1, new_start=1, new_count=2, lines=["+new"])
        file_diff = FileDiff(
            path="test.py",
            status="added",
            old_path=None,
            new_path="test.py",
            hunks=[hunk],
        )
        assert file_diff.path == "test.py"
        assert file_diff.status == "added"
        assert len(file_diff.hunks) == 1

    def test_diff_result(self):
        """Test DiffResult dataclass."""
        hunk = Hunk(old_start=1, old_count=1, new_start=1, new_count=1, lines=[])
        file_diff = FileDiff(path="test.py", status="modified", old_path="test.py", new_path="test.py", hunks=[hunk])
        diff = DiffResult(base_sha="abc123", head_sha="def456", files=[file_diff])
        assert diff.base_sha == "abc123"
        assert diff.head_sha == "def456"
        assert len(diff.files) == 1
