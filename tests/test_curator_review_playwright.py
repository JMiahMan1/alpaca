"""Playwright tests for curator review page - comprehensive headless tests with fake Curator."""

import json
import os
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import ClassVar
from urllib.parse import parse_qs, urlparse

import pytest

# Skip cleanly if playwright not installed
sync_playwright = pytest.importorskip("playwright.sync_api").sync_playwright

# Import Flask app for testing
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from web.app import app as flask_app  # noqa: E402


class FakeCuratorHandler(BaseHTTPRequestHandler):
    """Fake Curator HTTP server for testing."""

    # Shared state (class variables for shared state across handler instances)
    reviews: ClassVar[dict] = {}
    comments: ClassVar[dict] = {}
    edits: ClassVar[dict] = {}
    verdicts: ClassVar[dict] = {}
    idempotency_keys: ClassVar[set] = set()

    def __init__(self, *args, **kwargs):
        # Initialize test data
        if not FakeCuratorHandler.reviews:
            FakeCuratorHandler.reviews["test-job-1"] = {
                "job_id": "test-job-1",
                "title": "Test Review",
                "kind": "code",
                "branch": "main",
                "state": "awaiting_review",
                "head_sha": "abc123def456",
                "updated_at": "2024-01-01T12:00:00Z",
                "brief": "Test review for playwright",
                "why": "Testing the review page",
                "question": "Should we approve?",
                "additions": 10,
                "deletions": 5,
                "files": [
                    {"path": "src/main.py", "old_path": "src/main.py", "status": "modified", "additions": 5, "deletions": 2, "generated": False, "too_large": False, "binary": False, "hunks": [
                        {"header": "@@ -1,3 +1,4 @@", "old_start": 1, "old_lines": 3, "new_start": 1, "new_lines": 4, "lines": [
                            {"type": "context", "old": 1, "new": 1, "text": "def hello():"},
                            {"type": "del", "old": 2, "new": None, "text": "    print('world')"},
                            {"type": "add", "old": None, "new": 2, "text": "    print('world!')"},
                            {"type": "add", "old": None, "new": 3, "text": "    print('new line')"},
                            {"type": "context", "old": 3, "new": 4, "text": "    return 0"}
                        ]}
                    ]},
                    {"path": "src/utils.py", "old_path": "src/utils.py", "status": "modified", "additions": 3, "deletions": 1, "generated": False, "too_large": False, "binary": False, "hunks": [
                        {"header": "@@ -10,2 +10,3 @@", "old_start": 10, "old_lines": 2, "new_start": 10, "new_lines": 3, "lines": [
                            {"type": "context", "old": 10, "new": 10, "text": "def util():"},
                            {"type": "del", "old": 11, "new": None, "text": "    return 1"},
                            {"type": "add", "old": None, "new": 11, "text": "    return 2"},
                            {"type": "context", "old": 11, "new": 12, "text": "    pass"}
                        ]}
                    ]}
                ],
                "commits": [
                    {"sha": "abc123def456", "subject": "Initial commit", "author": "test", "at": "2024-01-01T12:00:00Z", "body": ""}
                ]
            }
            FakeCuratorHandler.comments["test-job-1"] = []
            FakeCuratorHandler.edits["test-job-1"] = {
                "src/main.py": {"content": "def hello():\n    print('world!')\n    print('new line')\n    return 0\n", "blob_sha": "blob123"},
                "src/utils.py": {"content": "def util():\n    return 2\n    pass\n", "blob_sha": "blob456"}
            }
            FakeCuratorHandler.verdicts["test-job-1"] = None

        super().__init__(*args, **kwargs)

    def log_message(self, format, *args):
        pass  # Suppress logging

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)

        if path == "/health":
            self.send_json(200, {"status": "ok"})
        elif path == "/api/jobs/test-job-1/diff":
            self.send_json(200, FakeCuratorHandler.reviews["test-job-1"])
        elif path == "/api/jobs/test-job-1/comments":
            self.send_json(200, {"comments": FakeCuratorHandler.comments["test-job-1"]})
        elif path == "/api/jobs/test-job-1/file":
            file_path = query.get("path", [""])[0]
            query.get("ref", [""])[0]
            if file_path in FakeCuratorHandler.edits["test-job-1"]:
                self.send_json(200, FakeCuratorHandler.edits["test-job-1"][file_path])
            else:
                self.send_json(404, {"error": "File not found"})
        elif path == "/api/routes/test/probe":
            self.send_json(200, {"status": "ok"})
        else:
            self.send_json(404, {"error": "Not found"})

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path

        content_length = int(self.headers.get('Content-Length', 0))
        body = json.loads(self.rfile.read(content_length).decode()) if content_length else {}

        if path == "/api/jobs/test-job-1/comments":
            # Validate required fields for line comment
            if "path" in body and "line" in body:
                # Line comment
                if not isinstance(body.get("path"), str) or not body["path"]:
                    self.send_json(400, {"error": "path is required for line comment"})
                    return
                if not isinstance(body.get("line"), int) or body["line"] < 0:
                    self.send_json(400, {"error": "line must be a non-negative integer"})
                    return
                if body.get("side") not in ("old", "new"):
                    self.send_json(400, {"error": "side must be 'old' or 'new'"})
                    return
                comment = {
                    "id": f"comment-{len(FakeCuratorHandler.comments['test-job-1']) + 1}",
                    "path": body["path"],
                    "side": body.get("side", "new"),
                    "line": body["line"],
                    "start_line": body.get("start_line", body["line"]),
                    "body": body.get("body", ""),
                    "author": body.get("author", "dashboard"),
                    "author_kind": "person",
                    "created_at": "2024-01-01T12:00:00Z",
                    "resolved": False
                }
            else:
                # General comment
                if not body.get("body"):
                    self.send_json(400, {"error": "body is required for general comment"})
                    return
                comment = {
                    "id": f"comment-{len(FakeCuratorHandler.comments['test-job-1']) + 1}",
                    "path": "",
                    "side": "",
                    "line": 0,
                    "start_line": 0,
                    "body": body["body"],
                    "author": body.get("author", "dashboard"),
                    "author_kind": "person",
                    "created_at": "2024-01-01T12:00:00Z",
                    "resolved": False
                }
            FakeCuratorHandler.comments["test-job-1"].append(comment)
            self.send_json(200, comment)
        elif path == "/api/jobs/test-job-1/verdict":
            # Validate verdict payload
            if not body.get("verdict"):
                self.send_json(400, {"error": "verdict is required"})
                return
            if body["verdict"] not in ("approve", "disapprove", "send_back", "comment"):
                self.send_json(400, {"error": "invalid verdict"})
                return
            if body["verdict"] in ("disapprove", "send_back") and not body.get("body"):
                self.send_json(400, {"error": "body is required for disapprove/send_back"})
                return
            idempotency_key = body.get("idempotency_key", "")
            if not idempotency_key:
                self.send_json(400, {"error": "idempotency_key is required"})
                return
            if idempotency_key in FakeCuratorHandler.idempotency_keys:
                self.send_json(200, {"status": "duplicate", "message": "Already processed"})
                return
            # Validate head_sha is hex
            head_sha = body.get("head_sha", "")
            if head_sha and not re.fullmatch(r"[0-9a-f]{40}", head_sha):
                self.send_json(400, {"error": "head_sha must be 40-char hex"})
                return
            FakeCuratorHandler.idempotency_keys.add(idempotency_key)
            FakeCuratorHandler.verdicts["test-job-1"] = body
            self.send_json(200, {"status": "ok", "verdict": body.get("verdict")})
        elif path == "/api/jobs/test-job-1/edits":
            # Validate edits payload - expects { files: [{ path, content, blob_sha }], message, head_sha, idempotency_key }
            files = body.get("files")
            if not isinstance(files, list) or not files:
                self.send_json(400, {"error": "files must be a non-empty array"})
                return
            message = body.get("message", "")
            if not message:
                self.send_json(400, {"error": "message is required"})
                return
            idempotency_key = body.get("idempotency_key", "")
            if not idempotency_key:
                self.send_json(400, {"error": "idempotency_key is required"})
                return
            head_sha = body.get("head_sha", "")
            if head_sha and not re.fullmatch(r"[0-9a-f]{40}", head_sha):
                self.send_json(400, {"error": "head_sha must be 40-char hex"})
                return

            # Check each file
            for file_edit in files:
                if not isinstance(file_edit, dict):
                    self.send_json(400, {"error": "each file must be an object"})
                    return
                file_path = file_edit.get("path", "")
                if not file_path or not isinstance(file_path, str):
                    self.send_json(400, {"error": "file path is required"})
                    return
                if "content" not in file_edit:
                    self.send_json(400, {"error": "file content is required"})
                    return
                blob_sha = file_edit.get("blob_sha", "")
                if blob_sha and not re.fullmatch(r"[0-9a-f]{40}", blob_sha):
                    self.send_json(400, {"error": "blob_sha must be 40-char hex"})
                    return
                expected_blob = FakeCuratorHandler.edits["test-job-1"].get(file_path, {}).get("blob_sha", "")
                if blob_sha and blob_sha != expected_blob:
                    self.send_json(409, {"error": "Conflict", "blob_sha": expected_blob})
                    return

            # All validations passed - apply edits
            for file_edit in files:
                file_path = file_edit["path"]
                FakeCuratorHandler.edits["test-job-1"][file_path] = {
                    "content": file_edit["content"],
                    "blob_sha": "new-blob-" + str(time.time())
                }
            self.send_json(200, {"status": "ok", "head_sha": "new-head-sha-" + str(time.time())})
        else:
            self.send_json(404, {"error": "Not found"})

    def do_PATCH(self):
        parsed = urlparse(self.path)
        path = parsed.path

        content_length = int(self.headers.get('Content-Length', 0))
        body = json.loads(self.rfile.read(content_length).decode()) if content_length else {}

        if path.startswith("/api/comments/"):
            comment_id = path.split("/")[-1]
            for comment in FakeCuratorHandler.comments["test-job-1"]:
                if comment["id"] == comment_id:
                    comment["resolved"] = body.get("resolved", False)
                    self.send_json(200, comment)
                    return
            self.send_json(404, {"error": "Comment not found"})
        else:
            self.send_json(404, {"error": "Not found"})

    def do_DELETE(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path.startswith("/api/comments/"):
            comment_id = path.split("/")[-1]
            FakeCuratorHandler.comments["test-job-1"] = [
                c for c in FakeCuratorHandler.comments["test-job-1"] if c["id"] != comment_id
            ]
            self.send_json(200, {"status": "ok"})
        else:
            self.send_json(404, {"error": "Not found"})

    def send_json(self, status, data):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())


class TestCuratorReviewPage:
    """Comprehensive headless tests for the curator review page."""

    @classmethod
    def setup_class(cls):
        """Start Flask app and fake Curator server."""
        # Start fake Curator server
        cls.curator_server = HTTPServer(('127.0.0.1', 0), FakeCuratorHandler)
        cls.curator_port = cls.curator_server.server_address[1]
        cls.curator_thread = threading.Thread(target=cls.curator_server.serve_forever, daemon=True)
        cls.curator_thread.start()

        # Start Flask app on a random free port
        cls.flask_port = cls._get_free_port()
        os.environ["CURATOR_URL"] = f"http://127.0.0.1:{cls.curator_port}"
        os.environ["CURATOR_TOKEN"] = "test-token"
        os.environ["ALPACA_API_KEY"] = "test-api-key"
        os.environ["SECRET_KEY"] = "test-secret-key"

        cls.flask_thread = threading.Thread(
            target=lambda: flask_app.run(host='127.0.0.1', port=cls.flask_port, debug=False, use_reloader=False),
            daemon=True
        )
        cls.flask_thread.start()

        # Wait for servers to start - poll instead of fixed sleep
        cls._wait_for_server(f"http://127.0.0.1:{cls.flask_port}", timeout=10)
        cls._wait_for_server(f"http://127.0.0.1:{cls.curator_port}/health", timeout=10)

        cls.base_url = f"http://127.0.0.1:{cls.flask_port}"
        cls.curator_url = f"http://127.0.0.1:{cls.curator_port}"

    @staticmethod
    def _get_free_port():
        import socket
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(('127.0.0.1', 0))
            return s.getsockname()[1]

    @staticmethod
    def _wait_for_server(url: str, timeout: float = 10.0):
        import urllib.error
        import urllib.request
        start = time.time()
        while time.time() - start < timeout:
            try:
                urllib.request.urlopen(url, timeout=1).close()
                return
            except (urllib.error.URLError, ConnectionError, TimeoutError):
                time.sleep(0.1)
        raise TimeoutError(f"Server at {url} did not start within {timeout}s")

    @classmethod
    def teardown_class(cls):
        """Stop servers."""
        cls.curator_server.shutdown()

    def _get_page(self, p, viewport=None):
        """Launch browser and navigate to review page."""
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport=viewport or {"width": 1440, "height": 900})

        # Set up authentication
        page.goto(self.base_url, timeout=10000)
        # Login with test API key
        page.fill('input[name="api_key"]', "test-api-key")
        page.click('button[type="submit"]')
        page.wait_for_url("**/", timeout=5000)

        # Navigate directly to review page
        page.goto(f"{self.base_url}/curator/review/test-job-1", timeout=10000)
        page.wait_for_selector("#curator-review-tabs", timeout=5000)

        return browser, page

    def test_four_verdict_choices_send_correct_body(self):
        """Test that each of the four verdict choices sends the correct body."""
        with sync_playwright() as p:
            browser, page = self._get_page(p)
            try:
                # Wait for verdict bar to load
                page.wait_for_selector("[data-verdict]", timeout=5000)

                # Test each verdict
                verdicts_to_test = [
                    ("approve", {}),
                    ("change_myself", {}),  # This opens editor, not a direct verdict
                    ("send_back", {"body": "Fix the bug in main.py"}),
                    ("disapprove", {"body": "Not ready for production"}),
                ]

                for verdict, extra in verdicts_to_test:
                    # Reset captured verdict
                    FakeCuratorHandler.verdicts["test-job-1"] = None

                    if verdict == "change_myself":
                        # Click change_myself - should open editor
                        page.click("[data-verdict='change_myself']")
                        page.wait_for_selector("#curator-editor-modal:not(.d-none)", timeout=5000)
                        # Close editor
                        page.click("#curator-editor-close")
                        page.wait_for_selector("#curator-editor-modal.d-none", timeout=2000)
                        continue

                    # For approve/disapprove/send_back, need to go through confirmation panel
                    page.click(f"[data-verdict='{verdict}']")
                    page.wait_for_selector(".curator-verdict-panel:not(.d-none)", timeout=3000)

                    if extra.get("body"):
                        page.fill(".curator-verdict-input", extra["body"])

                    page.click(".curator-verdict-actions button:has-text('Confirm')")
                    page.wait_for_selector(".curator-verdict-panel.d-none", timeout=3000)

                    # Wait for verdict to be processed
                    page.wait_for_timeout(500)

                    # Verify verdict was sent with correct body
                    verdict_data = FakeCuratorHandler.verdicts["test-job-1"]
                    assert verdict_data is not None, f"Verdict {verdict} was not captured"
                    assert verdict_data.get("verdict") == verdict, f"Wrong verdict: {verdict_data.get('verdict')}"
                    if extra.get("body"):
                        assert verdict_data.get("body") == extra["body"], f"Wrong body for {verdict}"

                # Verify idempotency - double click should not send twice
                FakeCuratorHandler.verdicts["test-job-1"] = None
                FakeCuratorHandler.idempotency_keys.clear()

                page.click("[data-verdict='approve']")
                page.wait_for_selector(".curator-verdict-panel:not(.d-none)", timeout=3000)
                page.click(".curator-verdict-actions button:has-text('Confirm')")
                page.wait_for_selector(".curator-verdict-panel.d-none", timeout=3000)
                page.wait_for_timeout(500)

                first_verdict = FakeCuratorHandler.verdicts["test-job-1"]
                assert first_verdict is not None

                # Try to submit again (should be idempotent)
                page.click("[data-verdict='approve']")
                page.wait_for_selector(".curator-verdict-panel:not(.d-none)", timeout=3000)
                page.click(".curator-verdict-actions button:has-text('Confirm')")
                page.wait_for_selector(".curator-verdict-panel.d-none", timeout=3000)
                page.wait_for_timeout(500)

                second_verdict = FakeCuratorHandler.verdicts["test-job-1"]
                # Should be same verdict (idempotent)
                assert second_verdict == first_verdict, "Idempotency key not working - double submit sent different verdict"

            finally:
                browser.close()

    def test_comment_draft_persists_over_reload(self):
        """Test that a comment draft is kept over a page reload."""
        with sync_playwright() as p:
            browser, page = self._get_page(p)
            try:
                # Go to Changes tab
                page.click("[data-tab='changes']")
                page.wait_for_selector(".curator-diff-file", timeout=3000)

                # Find first comment toggle and click
                page.click(".curator-comment-toggle:first-of-type")
                page.wait_for_selector(".curator-comment-thread:not(.d-none)", timeout=2000)

                # Type in comment textarea
                draft_text = "This is a draft comment that should persist"
                page.fill(".curator-comment-input", draft_text)
                page.wait_for_timeout(200)  # Allow draft save

                # Reload page
                page.reload()
                page.wait_for_selector("#curator-review-tabs", timeout=5000)

                # Go back to Changes tab
                page.click("[data-tab='changes']")
                page.wait_for_selector(".curator-diff-file", timeout=3000)

                # Click comment toggle again
                page.click(".curator-comment-toggle:first-of-type")
                page.wait_for_selector(".curator-comment-thread:not(.d-none)", timeout=2000)

                # Check draft is restored
                textarea_value = page.input_value(".curator-comment-input")
                assert textarea_value == draft_text, f"Draft not persisted: got '{textarea_value}'"

            finally:
                browser.close()

    def test_edit_and_save_file(self):
        """Test editing a file in the editor and saving."""
        with sync_playwright() as p:
            browser, page = self._get_page(p)
            try:
                # Click "Change code myself"
                page.click("[data-verdict='change_myself']")
                page.wait_for_selector("#curator-editor-modal:not(.d-none)", timeout=5000)

                # Wait for file list to load
                page.wait_for_selector(".curator-editor-file-item", timeout=3000)

                # Click first file
                page.click(".curator-editor-file-item:first-of-type")
                page.wait_for_selector("#curator-editor-textarea", timeout=2000)

                # Get original content
                original_content = page.input_value("#curator-editor-textarea")

                # Modify content
                new_content = original_content + "\n# Added by test\n"
                page.fill("#curator-editor-textarea", new_content)

                # Click save
                page.click("#curator-editor-save")
                page.wait_for_selector("#curator-editor-status:has-text('Saved successfully')", timeout=5000)

                # Verify edit was sent to server
                # Check the fake curator server received the edit
                file_path = "src/main.py"
                assert file_path in FakeCuratorHandler.edits["test-job-1"]
                assert FakeCuratorHandler.edits["test-job-1"][file_path]["content"] == new_content

                # Close editor
                page.click("#curator-editor-close")
                page.wait_for_selector("#curator-editor-modal.d-none", timeout=2000)

            finally:
                browser.close()

    def test_409_conflict_handling(self):
        """Test that 409 conflict shows proper resolution options."""
        with sync_playwright() as p:
            browser, page = self._get_page(p)
            try:
                # Click "Change code myself"
                page.click("[data-verdict='change_myself']")
                page.wait_for_selector("#curator-editor-modal:not(.d-none)", timeout=5000)

                # Wait for file list
                page.wait_for_selector(".curator-editor-file-item", timeout=3000)
                page.click(".curator-editor-file-item:first-of-type")
                page.wait_for_selector("#curator-editor-textarea", timeout=2000)

                # Modify content
                original_content = page.input_value("#curator-editor-textarea")
                modified_content = original_content + "\n# My change\n"
                page.fill("#curator-editor-textarea", modified_content)

                # Simulate 409 by changing the expected blob_sha on server
                FakeCuratorHandler.edits["test-job-1"]["src/main.py"]["blob_sha"] = "different-blob-sha"

                # Click save - should get 409
                page.click("#curator-editor-save")
                page.wait_for_selector("#curator-editor-status:has-text('File was modified by another process')", timeout=5000)

                # Check conflict resolution UI is shown
                assert page.locator("#curator-editor-status >> text='Save Anyway (Replace Newer Version)'").is_visible()
                assert page.locator("#curator-editor-status >> text='Copy My Text'").is_visible()
                assert page.locator("#curator-editor-status >> text='Use Newer File'").is_visible()

                # Click "Copy My Text"
                page.click("#curator-editor-status >> text='Copy My Text'")
                page.wait_for_selector("#curator-editor-status >> text='Your version copied to clipboard'", timeout=2000)

                # Click "Use Newer File"
                page.click("#curator-editor-status >> text='Use Newer File'")
                page.wait_for_timeout(200)

                # Verify textarea now has server content (original)
                current_content = page.input_value("#curator-editor-textarea")
                assert current_content == original_content, "Use Newer File did not load server content"

                # Modify again
                page.fill("#curator-editor-textarea", modified_content)

                # Click "Save Anyway"
                # First need to restore the correct blob_sha for save to work
                FakeCuratorHandler.edits["test-job-1"]["src/main.py"]["blob_sha"] = "new-blob-test"
                page.click("#curator-editor-status >> text='Save Anyway (Replace Newer Version)'")
                page.wait_for_selector("#curator-editor-status:has-text('Saved - replaced newer version')", timeout=5000)

            finally:
                browser.close()

    @pytest.mark.parametrize("width", [360, 768, 1440])
    def test_no_horizontal_scroll_at_width(self, width):
        """Test no horizontal scrolling at various viewport widths."""
        with sync_playwright() as p:
            browser, page = self._get_page(p, viewport={"width": width, "height": 844})
            try:
                page.wait_for_selector("#curator-review-tabs", timeout=5000)

                # Check for horizontal overflow
                has_horizontal_scroll = page.evaluate(
                    "() => document.documentElement.scrollWidth > window.innerWidth"
                )
                assert not has_horizontal_scroll, f"Horizontal scroll detected at {width}px width"

                # Also check the review page content specifically
                page.wait_for_selector("#view-curator-review:not(.d-none)", timeout=3000)
                review_scroll = page.evaluate(
                    "() => document.getElementById('view-curator-review').scrollWidth > document.getElementById('view-curator-review').clientWidth"
                )
                assert not review_scroll, f"Review page horizontal scroll at {width}px"

            finally:
                browser.close()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
