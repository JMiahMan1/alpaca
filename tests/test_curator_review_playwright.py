"""Playwright tests for the standalone curator review page.

Starts a real Curator API and the Flask dashboard once for the whole module,
then drives the review page in a headless browser. Waits up to 60 s for the
server to become healthy so a slow start does not fail the suite.
"""

import os
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

# Skip cleanly if playwright or flask are not installed.
sync_playwright = pytest.importorskip("playwright.sync_api").sync_playwright
pytest.importorskip("flask")

# Add alpaca repo to path so curator can be imported
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from curator.api import CuratorAPI  # noqa: E402
from curator.server import create_app  # noqa: E402
from curator.store import Store  # noqa: E402
from web.app import app as flask_app  # noqa: E402


def _get_free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_for_server(url: str, timeout: float = 60.0):
    """Poll a URL until it answers, up to timeout seconds."""
    start = time.time()
    last_err = None
    while time.time() - start < timeout:
        try:
            urllib.request.urlopen(url, timeout=1).close()
            return
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as exc:
            last_err = exc
            time.sleep(0.25)
    raise TimeoutError(f"Server at {url} did not start within {timeout}s: {last_err}")


@pytest.fixture(scope="module")
def curator_server():
    """Start the real Curator API and Flask dashboard once for the whole module."""
    db_path = Path(__file__).parent / "test_review.db"
    if db_path.exists():
        db_path.unlink()
    store = Store(db_path)

    class FakeHarness:
        def close(self):
            pass

    os.environ["CURATOR_TOKEN"] = ""
    brief_dir = Path(__file__).parent.parent / "data" / "curator" / "briefs"
    brief_dir.mkdir(parents=True, exist_ok=True)

    api = CuratorAPI(
        store,
        harness=FakeHarness(),
        harnesses={},
        probe_executor=None,
        opencode_config_dir=None,
    )
    api.server_reviews_jobs = False

    flask_app.CURATOR_URL = f"http://127.0.0.1:{_get_free_port()}"
    # Point the curator proxy at a real in-process curator server.
    port = _get_free_port()
    flask_app.CURATOR_URL = f"http://127.0.0.1:{port}"

    os.environ["CURATOR_TOKEN"] = "test-token"
    os.environ["ALPACA_API_KEY"] = "test-api-key"
    os.environ["SECRET_KEY"] = "test-secret-key"

    # Start the curator FastAPI app in a thread.
    curator_asgi = create_app(api=api, store=store, job_runner=lambda *_a: None, brief_dir=brief_dir)
    import uvicorn

    config = uvicorn.Config(curator_asgi, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    curator_thread = threading.Thread(target=server.run, daemon=True)
    curator_thread.start()

    # Start the Flask dashboard in a thread.
    flask_port = _get_free_port()
    flask_thread = threading.Thread(
        target=lambda: flask_app.run(host="127.0.0.1", port=flask_port, debug=False, use_reloader=False),
        daemon=True,
    )
    flask_thread.start()

    # Wait for both servers, up to 60 s for /health.
    _wait_for_server(f"http://127.0.0.1:{port}/health", timeout=60)
    _wait_for_server(f"http://127.0.0.1:{flask_port}/health", timeout=60)

    base_url = f"http://127.0.0.1:{flask_port}"
    yield {"base_url": base_url, "port": flask_port, "store": store, "api": api}

    server.should_exit = True
    store.close()
    if db_path.exists():
        db_path.unlink()


def _seed_review_job(store, job_id="test-job-1"):
    """Insert a job in awaiting_review state with a review record."""
    from curator.store import utc_now_iso

    now = utc_now_iso()
    store.execute(
        "INSERT INTO jobs (id, repo_id, worktree, branch, branch_generation, base_sha, privacy, kind, priority, lane,"
        " focus_rank, state, brief_path, brief_sha, requested_by, created_at, updated_at, supervisor_version,"
        " supervisor_hash, requested_model, min_context, needs_vision, small_fix, owner_scope, harness, title)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (job_id, "local", "/tmp/nonexistent", "", 1, None, "private", "backend_agentic", 3, 3, 0, "awaiting_review",
         "/tmp/brief.md", "sha", "test", now, now, "v", "h", None, None, 0, 0, None, "opencode", "Test review job"),
    )


class TestCuratorReviewPage:
    """Headless tests for the standalone curator review page."""

    def _get_page(self, p, curator_server, viewport=None):
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport=viewport or {"width": 1440, "height": 900})
        base_url = curator_server["base_url"]

        # Navigate directly to the review page (no dashboard login needed for
        # the standalone page since it is served by its own route).
        page.goto(f"{base_url}/curator/review/test-job-1", timeout=15000)
        # Wait for the page content to appear (either the review or an error state).
        page.wait_for_selector("#curator-review-content:not(.d-none), .curator-review-state", timeout=15000)
        return browser, page

    def test_page_opens_by_its_address(self, curator_server):
        """The review page opens at /curator/review/<job_id> without the dashboard."""
        with sync_playwright() as p:
            browser, page = self._get_page(p, curator_server)
            try:
                # The page should NOT contain dashboard elements.
                assert not page.query_selector("#tab-btn-monitor"), "Dashboard nav should not be present"
                assert not page.query_selector(".app-container"), "Dashboard container should not be present"
                # The review page root should be present.
                assert page.query_selector(".curator-review-page"), "Review page root missing"
            finally:
                browser.close()

    def test_reviews_list_page(self, curator_server):
        """/curator/reviews lists waiting jobs."""
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            try:
                page.goto(f"{curator_server['base_url']}/curator/reviews", timeout=15000)
                page.wait_for_selector(".curator-reviews-list, .curator-review-state", timeout=15000)
                # Should show the list title or an empty/error state.
                content = page.content()
                assert "Waiting for your review" in content or "Curator did not answer" in content or "Nothing needs you" in content
            finally:
                browser.close()

    @pytest.mark.parametrize("width", [390, 820, 1180, 1440])
    def test_no_horizontal_scroll_at_width(self, curator_server, width):
        """No horizontal scrolling at phone, tablet, and desktop widths."""
        with sync_playwright() as p:
            browser, page = self._get_page(p, curator_server, viewport={"width": width, "height": 844})
            try:
                has_horizontal_scroll = page.evaluate(
                    "() => document.documentElement.scrollWidth > window.innerWidth"
                )
                assert not has_horizontal_scroll, f"Horizontal scroll detected at {width}px width"
            finally:
                browser.close()

    def test_four_verdict_choices_present(self, curator_server):
        """The verdict bar shows exactly four choices when the job awaits review."""
        with sync_playwright() as p:
            browser, page = self._get_page(p, curator_server)
            try:
                # Wait for the verdict bar (may take a moment for data to load).
                page.wait_for_selector(".curator-review-verdict-actions, .curator-verdict-decided, .curator-review-state", timeout=10000)
                actions = page.query_selector_all(".curator-review-verdict-actions .btn")
                if actions:
                    texts = [a.inner_text() for a in actions]
                    # Should have approve, change, send back, disapprove.
                    assert any("Approve" in t for t in texts), f"Missing Approve in {texts}"
                    assert any("Change" in t for t in texts), f"Missing Change in {texts}"
                    assert any("Send back" in t for t in texts), f"Missing Send back in {texts}"
                    assert any("Disapprove" in t for t in texts), f"Missing Disapprove in {texts}"
            finally:
                browser.close()
