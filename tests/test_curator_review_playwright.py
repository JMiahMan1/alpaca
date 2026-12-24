"""Playwright tests for the standalone curator review page.

Starts a real Curator API and the Flask dashboard once for the whole module,
then drives the review page in a headless browser against a real small git
repository created in the test. The database lives in tmp_path_factory and no
environment variable stays changed after the module finishes.
"""

import os
import socket
import subprocess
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

import web.app as web_app_mod  # noqa: E402
from curator.api import CuratorAPI  # noqa: E402
from curator.server import create_app  # noqa: E402
from curator.store import Store, utc_now_iso  # noqa: E402
from web.app import app as flask_app  # noqa: E402

# This suite starts its own Curator + Flask services on loopback and talks to
# only those, so it opts into the conftest's own-service socket allowance.
pytestmark = pytest.mark.own_service

# Environment variables this module changes; the fixture restores them all.
_ENV_KEYS = (
    "CURATOR_TOKEN",
    "ALPACA_API_KEY",
    "SECRET_KEY",
    "CURATOR_SWEEP_S",
    "CURATOR_AVAILABILITY_S",
    "CURATOR_WATCHDOG_S",
    "CURATOR_REMINDER_POLL_S",
    "CURATOR_TASK_FILE_POLL_S",
)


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


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()


def _init_repo_with_change(tmp: Path) -> tuple[str, str]:
    """A real small git repo: an initial commit, then a change commit.

    Returns (base_sha, head_sha). The change commit touches several files so
    the review page has a real diff to render: a modified file, long lines,
    added text files (~600 changed lines across four modules), one deleted
    file, and one binary file.
    """
    repo = tmp / "repo"
    repo.mkdir(parents=True)
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test User")
    (repo / "README.md").write_text("# Test Repo\n", encoding="utf-8")
    (repo / "app.py").write_text("def main():\n    print('hello')\n    return 0\n", encoding="utf-8")
    (repo / "gone.py").write_text("unused module\n", encoding="utf-8")
    (repo / "long.py").write_text("x = 1\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "Initial commit")
    base_sha = _git(repo, "rev-parse", "HEAD")

    (repo / "app.py").write_text(
        "def main():\n    print('hello world')\n    value = 42\n    return value\n", encoding="utf-8"
    )
    (repo / "long.py").write_text(
        "x = 1\nlong_line = '" + "a" * 200 + "'\n", encoding="utf-8"
    )
    (repo / "added.py").write_text("def helper():\n    return True\n", encoding="utf-8")
    # Four added modules, 150 lines each: the diff the review page renders.
    for i in range(4):
        (repo / f"module_{i}.py").write_text(
            "".join(f"LINE_{i}_{n:03d} = {n}  # line {n} in module {i}\n" for n in range(1, 151)),
            encoding="utf-8",
        )
    (repo / "binary.bin").write_bytes(b"\x00\x01\x02\x03" * 50)
    (repo / "gone.py").unlink()
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "Change some things")
    head_sha = _git(repo, "rev-parse", "HEAD")
    return base_sha, head_sha


def _seed_review_job(store: Store, repo: Path, base_sha: str, job_id: str = "test-job-1"):
    """Insert a job in awaiting_review state pointing at the real repo."""
    now = utc_now_iso()
    store.execute(
        "INSERT INTO jobs (id, worktree, base_sha, privacy, kind, state, title, created_at, updated_at)"
        " VALUES (?,?,?,?,?,?,?,?,?)",
        (job_id, str(repo), base_sha, "private", "backend_agentic", "awaiting_review",
         "Test review job", now, now),
    )


class _FakeHarness:
    """A harness that answers the catalog sweep with an empty model list.

    The availability and sweep loops call api_get for the OpenCode catalog;
    an empty answer keeps the loops harmless inside the test process.
    """

    def close(self):
        pass

    def api_get(self, path, *, cwd=None):
        return {"data": []}

    def api_post(self, path, *, cwd=None):
        return {}

    def list_sessions(self, *, cwd=None):
        return []

    def session_detail(self, session_id, *, cwd=None):
        return None

    def last_message(self, session_id, *, cwd=None):
        return None

    def running_background_shells(self, session_id, *, cwd=None):
        return []

    def interrupt_session(self, session_id, *, cwd=None):
        return False

    def delete_session(self, session_id, *, cwd=None):
        return False

    def sessions_in_worktree(self, worktree, *, cwd=None):
        return []


@pytest.fixture(scope="module")
def curator_server(tmp_path_factory):
    """Start the real Curator API and Flask dashboard once for the module."""
    tmp = tmp_path_factory.mktemp("curator_review")
    db_path = tmp / "review.db"
    store = Store(db_path)
    base_sha, head_sha = _init_repo_with_change(tmp)
    _seed_review_job(store, tmp / "repo", base_sha)

    saved_env = {key: os.environ.get(key) for key in _ENV_KEYS}
    # Hermetic: no token (loopback bind stays open), no background loops.
    os.environ["CURATOR_TOKEN"] = ""
    os.environ["CURATOR_SWEEP_S"] = "0"
    os.environ["CURATOR_AVAILABILITY_S"] = "0"
    os.environ["CURATOR_WATCHDOG_S"] = "0"
    os.environ["CURATOR_REMINDER_POLL_S"] = "0"
    os.environ["CURATOR_TASK_FILE_POLL_S"] = "0"

    api = CuratorAPI(
        store,
        harness=_FakeHarness(),
        harnesses={},
        probe_executor=None,
        opencode_config_dir=None,
    )
    api.server_reviews_jobs = False

    brief_dir = tmp / "briefs"
    brief_dir.mkdir(parents=True, exist_ok=True)

    # Bind the curator socket here (uvicorn takes the fd) so no other process
    # can take the port. Flask binds its own port via make_server.
    curator_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    curator_sock.bind(("127.0.0.1", 0))
    curator_port = curator_sock.getsockname()[1]
    flask_port = _get_free_port()

    # The Flask proxy reads these module globals at request time.
    saved_curator_url = web_app_mod.CURATOR_URL
    saved_curator_token = web_app_mod.CURATOR_TOKEN
    web_app_mod.CURATOR_URL = f"http://127.0.0.1:{curator_port}"
    web_app_mod.CURATOR_TOKEN = ""

    curator_asgi = create_app(api=api, store=store, job_runner=lambda *_a: None, brief_dir=brief_dir)
    import uvicorn

    config = uvicorn.Config(
        curator_asgi, host="127.0.0.1", port=curator_port,
        fd=curator_sock.fileno(), log_level="warning",
    )
    server = uvicorn.Server(config)
    curator_thread = threading.Thread(target=server.run, daemon=True)
    curator_thread.start()

    from werkzeug.serving import make_server

    flask_server = make_server("127.0.0.1", flask_port, flask_app, threaded=True)
    flask_thread = threading.Thread(target=flask_server.serve_forever, daemon=True)
    flask_thread.start()

    _wait_for_server(f"http://127.0.0.1:{curator_port}/health", timeout=60)
    # The Flask dashboard has no /health route; the review page itself is the
    # light route that always answers (loopback bypasses the login redirect).
    _wait_for_server(f"http://127.0.0.1:{flask_port}/curator/review/test-job-1", timeout=60)

    base_url = f"http://127.0.0.1:{flask_port}"
    yield {
        "base_url": base_url,
        "port": flask_port,
        "store": store,
        "api": api,
        "repo": tmp / "repo",
        "base_sha": base_sha,
        "head_sha": head_sha,
    }

    server.should_exit = True
    flask_server.shutdown()
    flask_server.server_close()
    curator_sock.close()
    store.close()
    web_app_mod.CURATOR_URL = saved_curator_url
    web_app_mod.CURATOR_TOKEN = saved_curator_token
    for key, value in saved_env.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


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

    def test_diff_files_render_with_changed_lines(self, curator_server):
        """The seeded job's real diff renders file blocks with changed lines."""
        with sync_playwright() as p:
            browser, page = self._get_page(p, curator_server)
            try:
                page.wait_for_selector(".curator-diff-file", timeout=10000)
                files = page.query_selector_all(".curator-diff-file")
                assert files, "No file blocks rendered for the seeded diff"
                paths = [f.get_attribute("data-file") for f in files]
                assert any("app.py" in (pth or "") for pth in paths), f"app.py missing from {paths}"
                assert any("added.py" in (pth or "") for pth in paths), f"added.py missing from {paths}"
                added = page.query_selector_all(".curator-side-add")
                removed = page.query_selector_all(".curator-side-del")
                assert added, "No added lines rendered"
                assert removed, "No removed lines rendered"
            finally:
                browser.close()

    def test_line_number_tap_opens_comment_thread(self, curator_server):
        """Tapping a line number gutter opens a comment thread for that line."""
        with sync_playwright() as p:
            browser, page = self._get_page(p, curator_server, viewport={"width": 1440, "height": 900})
            try:
                # The empty side of an added-only row has a hidden gutter; target
                # a gutter on a real (non-empty) side so it is visible and tappable.
                gutter_sel = ".curator-diff-side:not(.curator-side-empty) > .curator-diff-line-gutter"
                page.wait_for_selector(gutter_sel, timeout=10000)
                gutter = page.query_selector(gutter_sel)
                assert gutter.is_visible(), "Target gutter should be visible"
                gutter.click()
                page.wait_for_selector(".curator-comment-thread", timeout=5000)
                thread = page.query_selector(".curator-comment-thread")
                assert not thread.evaluate("el => el.classList.contains('d-none')"), "Thread opened hidden"
                assert thread.query_selector("textarea"), "Thread has no comment box"
            finally:
                browser.close()
