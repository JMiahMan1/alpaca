"""Hermetic Playwright tests for the curator ratings fold feature.

Tests the fold/unfold behavior of unrated models in the ratings panel.
No real Curator API is needed: the test serves a static HTML page with
curator.js and route-mocks the /api/curator/models/ratings* fetch.
"""

from __future__ import annotations

import json
import os
import re
import threading

import pytest

# Skip cleanly if playwright is not installed.
sync_playwright = pytest.importorskip("playwright.sync_api").sync_playwright

pytestmark = [pytest.mark.own_service, pytest.mark.timeout(60)]

# ---------------------------------------------------------------------------
# Test data: a small set of models with mixed rated/unrated status
# ---------------------------------------------------------------------------

MODELS = [
    {
        "model": "openrouter/rated-model-1",
        "tokens_per_second": 24.5,
        "median_time_to_finish_s": 95,
        "jobs_worked": 6,
        "accuracy": 0.92,
        "completeness": 1.0,
        "findings_confirmed": 0,
        "all_round_score": 84.2,
    },
    {
        "model": "openrouter/new-model",
        "tokens_per_second": "unknown",
        "median_time_to_finish_s": "unknown",
        "jobs_worked": 1,
        "accuracy": "unknown",
        "completeness": "unknown",
        "findings_confirmed": 0,
        "all_round_score": "unknown",
    },
    {
        "model": "openrouter/rated-model-2",
        "tokens_per_second": 18.3,
        "median_time_to_finish_s": 120,
        "jobs_worked": 8,
        "accuracy": 0.88,
        "completeness": 0.9,
        "findings_confirmed": 1,
        "all_round_score": 76.5,
    },
    {
        "model": "openrouter/another-new",
        "tokens_per_second": "unknown",
        "median_time_to_finish_s": "unknown",
        "jobs_worked": 2,
        "accuracy": "unknown",
        "completeness": "unknown",
        "findings_confirmed": 0,
        "all_round_score": "unknown",
    },
]

RATINGS_API_BODY = json.dumps({
    "period": "30",
    "count": len(MODELS),
    "min_jobs_to_win": 3,  # Need at least 3 jobs to be considered "rated"
    "models": MODELS,
    "winners": {
        "writer": {"model": "openrouter/rated-model-1", "jobs": 6, "accuracy": 0.92},
        "reviewer": {"model": "openrouter/rated-model-2", "jobs": 8, "findings_confirmed": 1},
        "fastest": {"model": "openrouter/rated-model-1", "jobs": 6, "median_time_to_finish_s": 95},
        "allround": {"model": "openrouter/rated-model-1", "jobs": 6, "all_round_score": 84.2},
    },
})

# ---------------------------------------------------------------------------
# Minimal HTML page: curator.js with the dashboard's own style
# ---------------------------------------------------------------------------

HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Ratings Fold Test</title>
  <style>__DASHBOARD_STYLE__</style>
</head>
<body>
  <div id="view-curator"><div id="curator-root">
    <button class="curator-subtab" data-curator-subtab="ratings">Ratings</button>
    <div class="curator-panel" data-curator-panel="ratings">
      <div class="curator-ratings">
        <div class="curator-ratings-controls">
          <button class="curator-subtab" data-ratings-period="7">7 days</button>
          <button class="curator-subtab active" data-ratings-period="30">30 days</button>
        </div>
      </div>
    </div>
  </div>
  </div>
  <script src="/static/js/curator.js"></script>
</body>
</html>"""


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def browser():
    """One headless Chromium for the whole module."""
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True)
        yield b
        b.close()


@pytest.fixture
def ratings_server():
    """Serve the minimal HTML page and curator.js on a local port."""
    from werkzeug.serving import make_server
    from werkzeug.wrappers import Request, Response

    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    with open(os.path.join(root, "web", "templates", "index.html"), encoding="utf-8") as f:
        style = next(x for x in re.findall(r"<style>(.*?)</style>", f.read(), re.S) if ".curator-ratings-fold" in x)

    def app(environ, start_response):
        request = Request(environ)
        path = request.path

        if path == "/":
            return Response(HTML_PAGE.replace("__DASHBOARD_STYLE__", style), content_type="text/html")(environ, start_response)
        elif path == "/static/js/curator.js":
            js_path = os.path.join(root, "web", "static", "js", "curator.js")
            with open(js_path, "rb") as f:
                content = f.read()
            return Response(content, content_type="application/javascript")(environ, start_response)
        else:
            from werkzeug.exceptions import NotFound
            raise NotFound()

    server = make_server("127.0.0.1", 0, app, threaded=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


@pytest.fixture
def page(browser, ratings_server):
    """Create a page with the ratings server and route-mock the API."""
    ctx = browser.new_context(viewport={"width": 1280, "height": 900})
    pg = ctx.new_page()
    pg.set_default_timeout(10000)

    # Route-mock the ratings API
    def handle_route(route):
        route.fulfill(
            status=200,
            content_type="application/json",
            body=RATINGS_API_BODY,
        )

    pg.route("**/api/curator/models/ratings*", handle_route)

    yield pg, ratings_server

    ctx.close()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestRatingsFold:
    """Hermetic Playwright tests for the ratings fold feature."""

    def test_folded_at_first_only_rated_visible(self, page):
        """At first, only rated models are visible; unrated are behind the fold button."""
        pg, base_url = page

        # Navigate to the page
        pg.goto(f"{base_url}/", wait_until="domcontentloaded")

        # Click the ratings subtab to trigger loadRatings
        pg.click('[data-curator-subtab="ratings"]')

        # Wait for the ratings panel to be rendered
        pg.wait_for_selector('[data-curator-panel="ratings"] [data-ratings-fold]', timeout=10000)

        # The fold button should exist
        fold_btn = pg.query_selector('[data-ratings-fold]')
        assert fold_btn is not None, "Fold button should exist in the DOM"

        # Button label should show unrated count: 2 unrated out of 4
        btn_text = fold_btn.inner_text().strip()
        assert "Show 2 models that are not rated yet" in btn_text, \
            f"Expected 'Show 2 models that are not rated yet' in '{btn_text}'"

        # Only rated models should be in the visible table (2 rated out of 4)
        # Note: at 1280px viewport, the table is visible (not cards)
        table_rows = pg.query_selector_all('[data-curator-panel="ratings"] tbody tr')
        # With folded=true, only rated models are displayed
        # We expect 2 rows (rated-model-1 and rated-model-2)
        assert len(table_rows) == 2, f"Expected 2 rated model rows, got {len(table_rows)}"

    def test_click_fold_opens_all_models(self, page):
        """Clicking the fold button opens all models and changes label to 'Show fewer'."""
        pg, base_url = page

        pg.goto(f"{base_url}/", wait_until="domcontentloaded")
        pg.click('[data-curator-subtab="ratings"]')
        pg.wait_for_selector('[data-curator-panel="ratings"] [data-ratings-fold]', timeout=10000)

        # Click the fold button
        pg.click('[data-ratings-fold]')
        pg.wait_for_timeout(200)  # re-render

        # Label should now say 'Show fewer' - re-query the button after re-render
        fold_btn = pg.query_selector('[data-ratings-fold]')
        assert fold_btn is not None
        btn_text = fold_btn.inner_text().strip()
        assert btn_text == "Show fewer", f"Expected 'Show fewer', got '{btn_text}'"

        # All models should now be visible (4 rows for 4 models)
        table_rows = pg.query_selector_all('[data-curator-panel="ratings"] tbody tr')
        assert len(table_rows) == 4, f"Expected 4 rows visible after opening, got {len(table_rows)}"

    def test_click_fold_folds_again(self, page):
        """Clicking the fold button again folds the unrated models back."""
        pg, base_url = page

        pg.goto(f"{base_url}/", wait_until="domcontentloaded")
        pg.click('[data-curator-subtab="ratings"]')
        pg.wait_for_selector('[data-curator-panel="ratings"] [data-ratings-fold]', timeout=10000)

        # Click to open
        pg.click('[data-ratings-fold]')
        pg.wait_for_timeout(200)

        # Click again to fold - re-query the button after re-render
        pg.click('[data-ratings-fold]')
        pg.wait_for_timeout(200)

        # Label should show unrated count again
        fold_btn = pg.query_selector('[data-ratings-fold]')
        assert fold_btn is not None
        btn_text = fold_btn.inner_text().strip()
        assert "Show 2 models that are not rated yet" in btn_text, \
            f"Expected fold closed label, got '{btn_text}'"

        # Only 2 rated models visible in table
        table_rows = pg.query_selector_all('[data-curator-panel="ratings"] tbody tr')
        assert len(table_rows) == 2, f"Expected 2 rated model rows after folding, got {len(table_rows)}"

    def test_sorting_works_while_folded(self, page):
        """Sorting column/direction works while the view is folded."""
        pg, base_url = page

        pg.goto(f"{base_url}/", wait_until="domcontentloaded")
        pg.click('[data-curator-subtab="ratings"]')
        pg.wait_for_selector('[data-curator-panel="ratings"] [data-ratings-fold]', timeout=10000)

        # Start folded, click sort by speed
        sort_btn = pg.query_selector('[data-ratings-sort="tokens_per_second"]')
        assert sort_btn is not None
        sort_btn.click()
        pg.wait_for_timeout(200)

        # Should still be folded (button label should mention "Show")
        fold_btn = pg.query_selector('[data-ratings-fold]')
        btn_text = fold_btn.inner_text().strip()
        assert "Show" in btn_text, "Should still be in folded mode after sort"

    def test_fold_state_kept_after_reload_of_numbers(self, page):
        """Fold state is kept when the page reloads its numbers (period button click)."""
        pg, base_url = page

        pg.goto(f"{base_url}/", wait_until="domcontentloaded")
        pg.click('[data-curator-subtab="ratings"]')
        pg.wait_for_selector('[data-curator-panel="ratings"] [data-ratings-fold]', timeout=10000)

        # Open the fold
        pg.click('[data-ratings-fold]')
        pg.wait_for_timeout(200)

        # Click the 7-day period button to reload numbers
        pg.click('[data-ratings-period="7"]')
        pg.wait_for_timeout(500)  # Wait for re-fetch and re-render

        # Fold state should still be open (button should say "Show fewer")
        fold_btn = pg.query_selector('[data-ratings-fold]')
        assert fold_btn is not None
        btn_text = fold_btn.inner_text().strip()
        assert btn_text == "Show fewer", f"Expected fold state kept after reload, got '{btn_text}'"

        # All 4 models should still be visible
        table_rows = pg.query_selector_all('[data-curator-panel="ratings"] tbody tr')
        assert len(table_rows) == 4, f"Expected 4 rows after reload, got {len(table_rows)}"

    @pytest.mark.parametrize("width", [320, 360, 768, 1280])
    def test_nothing_is_cut_off_at_any_width(self, page, width):
        pg, base_url = page
        pg.set_viewport_size({"width": width, "height": 780})
        pg.goto(f"{base_url}/", wait_until="domcontentloaded")
        pg.evaluate("document.documentElement.style.fontSize = '130%'")
        pg.click('[data-curator-subtab="ratings"]')
        pg.click("[data-ratings-fold]")
        assert pg.inner_text("[data-ratings-fold]") == "Show fewer"
        pg.click("[data-ratings-fold]")
        cut_off = pg.evaluate("""() => [...document.querySelectorAll(
            '.curator-ratings-model-name, .curator-pill, [data-ratings-fold], .curator-ratings-card-value')]
            .filter((el) => el.checkVisibility() && getComputedStyle(el).display !== 'inline'
                && el.scrollWidth > el.clientWidth + 1).map((el) => el.innerText)""")
        assert cut_off == []
        button = pg.locator("[data-ratings-fold]").bounding_box()
        assert button["height"] >= 44 and button["x"] >= 0 and button["x"] + button["width"] <= width
        shown = ".curator-ratings-card" if width <= 640 else "tbody tr"
        assert pg.locator(f'[data-curator-panel="ratings"] {shown}').locator("visible=true").count() == 2

    @pytest.mark.parametrize(("rated", "label"), [(3, "Show 1 model that is not rated yet"), (0, None), (4, None)])
    def test_the_button_is_there_only_when_it_helps(self, page, rated, label):
        """One is "1 model"; with none or all rated there is nothing to fold and the whole list shows."""
        pg, base_url = page
        body = json.loads(RATINGS_API_BODY)
        for n, model in enumerate(body["models"]):
            model["jobs_worked"] = 6 if n < rated else 1
        pg.route("**/api/curator/models/ratings*", lambda route: route.fulfill(json=body))
        pg.goto(f"{base_url}/", wait_until="domcontentloaded")
        pg.click('[data-curator-subtab="ratings"]')
        pg.wait_for_selector('[data-curator-panel="ratings"] tbody tr')
        button = pg.locator("[data-ratings-fold]")
        assert button.all_inner_texts() == ([label] if label else [])
        assert pg.locator('[data-curator-panel="ratings"] tbody tr').count() == (3 if label else 4)
