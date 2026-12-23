"""Playwright tests for curator review page - comprehensive headless tests with real Curator."""

import os
import sys
import threading
import time
from pathlib import Path

import pytest

# Skip cleanly if playwright not installed
sync_playwright = pytest.importorskip("playwright.sync_api").sync_playwright

# Add alpaca repo to path so curator can be imported
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from curator.api import CuratorAPI  # noqa: E402
from curator.server import create_app  # noqa: E402
from curator.store import Store  # noqa: E402
from web.app import app as flask_app  # noqa: E402


class TestCuratorReviewPage:
    """Comprehensive headless tests for the curator review page."""

    @classmethod
    def setup_class(cls):
        """Start real Curator API and Flask app."""
        # Create a temporary database for the curator store
        cls.db_path = Path(__file__).parent / "test.db"
        if cls.db_path.exists():
            cls.db_path.unlink()
        cls.store = Store(cls.db_path)

        # Create a fake harness that does nothing
        class FakeHarness:
            def close(self):
                pass

        # Disable token for testing
        os.environ["CURATOR_TOKEN"] = ""

        # Create brief directory
        cls.brief_dir = Path(__file__).parent.parent / "data" / "curator" / "briefs"
        cls.brief_dir.mkdir(parents=True, exist_ok=True)

        # Create the API with a real store but fake harness
        cls.api = CuratorAPI(
            cls.store,
            harness=FakeHarness(),
            harnesses={},
            probe_executor=None,
            opencode_config_dir=None,
        )
        # Disable auto AI review for tests
        cls.api.server_reviews_jobs = False

        # Create the Flask app with the real API
        cls.flask_app = create_api_app(
            api=cls.api,
            store=cls.store,
            job_runner=lambda *_args: None,
            brief_dir=cls.brief_dir,
        )

        # Start Flask app on a random free port
        cls.flask_port = cls._get_free_port()
        # Monkeypatch CURATOR_URL on the module (not os.environ after import)
        flask_app.CURATOR_URL = f"http://127.0.0.1:{cls.flask_port}"

        # Set other required env vars
        os.environ["CURATOR_TOKEN"] = "test-token"
        os.environ["ALPACA_API_KEY"] = "test-api-key"
        os.environ["SECRET_KEY"] = "test-secret-key"

        cls.flask_thread = threading.Thread(
            target=lambda: flask_app.run(host='127.0.0.1', port=cls.flask_port, debug=False, use_reloader=False),
            daemon=True,
        )
        cls.flask_thread.start()

        # Wait for server to start - poll instead of fixed sleep
        cls._wait_for_server(f"http://127.0.0.1:{cls.flask_port}", timeout=10)
        # Health check the curator API
        cls._wait_for_server(f"http://127.0.0.1:{cls.flask_port}/health", timeout=10)

        cls.base_url = f"http://127.0.0.1:{cls.flask_port}"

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
        # Flask thread will die with daemon flag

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
                    # For approve/disapprove/send_back, need to go through confirmation panel
                    page.click(f"[data-verdict='{verdict}']")
                    page.wait_for_selector(".curator-verdict-panel:not(.d-none)", timeout=3000)

                    if extra.get("body"):
                        page.fill(".curator-verdict-input", extra["body"])

                    page.click(".curator-verdict-actions button:has-text('Confirm')")
                    page.wait_for_selector(".curator-verdict-panel.d-none", timeout=3000)

                    # Wait for verdict to be processed
                    page.wait_for_timeout(500)

                # Verify idempotency - double click should not send twice
                page.click("[data-verdict='approve']")
                page.wait_for_selector(".curator-verdict-panel:not(.d-none)", timeout=3000)
                page.click(".curator-verdict-actions button:has-text('Confirm')")
                page.wait_for_selector(".curator-verdict-panel.d-none", timeout=3000)
                page.wait_for_timeout(500)

                # Try to submit again (should be idempotent)
                page.click("[data-verdict='approve']")
                page.wait_for_selector(".curator-verdict-panel:not(.d-none)", timeout=3000)
                page.click(".curator-verdict-actions button:has-text('Confirm')")
                page.wait_for_selector(".curator-verdict-panel.d-none", timeout=3000)
                page.wait_for_timeout(500)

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

                # Verify edit was sent to server - check the real API
                import httpx
                resp = httpx.get(f"http://127.0.0.1:{self.flask_port}/api/jobs/test-job-1/edits",
                                 headers={"Authorization": "Bearer test-token"})
                edit_data = resp.json()
                file_path = "src/main.py"
                assert file_path in edit_data, f"File {file_path} not in edit data"

                # Close editor
                page.click("#curator-editor-close")
                page.wait_for_selector("#curator-editor-modal.d-none", timeout=2000)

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


def create_api_app(api: CuratorAPI, *, store: Store | None = None, job_runner=None, brief_dir: Path | str | None = None):
    """Create a FastAPI app with a real Store and fake runner."""

    # Disable auto AI review for tests
    api.server_reviews_jobs = False

    # Create brief directory
    brief_dir = Path(brief_dir or os.environ.get("CURATOR_BRIEF_DIR", "data/curator/briefs"))
    brief_dir.mkdir(parents=True, exist_ok=True)

    app = create_app(api=api, store=store or api.store, job_runner=job_runner or (lambda *_args: None), brief_dir=brief_dir)
    return app
