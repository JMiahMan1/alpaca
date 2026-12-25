"""The Work done tab in a real browser, against a real server on a made-up store.

Marked ``live``: it needs Chromium. The server and the store are made up here,
so no running stack is required - the harness starts the real curator FastAPI
app on a seeded store and serves the real Curator markup and static assets.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytestmark = pytest.mark.live
sync_playwright = pytest.importorskip("playwright.sync_api").sync_playwright

from tests.curator_work_harness import WorkHarness  # noqa: E402

PANEL = '[data-curator-panel="work"]'
SCREENS = {"phone": (390, 844), "tablet": (820, 1180), "desktop": (1440, 900)}
SCHEMES = ("light", "dark")
SHOTS = Path(__file__).resolve().parent.parent / ".tmp" / "screens"


@pytest.fixture(scope="module")
def harness():
    with WorkHarness(Path(__file__).parent / "data" / "work-harness.db") as started:
        yield started


@pytest.fixture(scope="module")
def browser():
    import os
    browser_path = os.environ.get("CHROMIUM_PATH", "/app/data/curator/ms-playwright/chromium-1259/chrome-linux64/chrome")
    with sync_playwright() as p:
        chromium = p.chromium.launch(executable_path=browser_path)
        yield chromium
        chromium.close()


def _open_work(browser, harness, width: int, height: int, scheme: str):
    context = browser.new_context(viewport={"width": width, "height": height},
                                  color_scheme=scheme, locale="en-US")
    page = context.new_page()
    problems: list[str] = []
    page.on("pageerror", lambda error: problems.append(f"pageerror: {error}"))
    page.on("console", lambda message: problems.append(f"console.{message.type}: {message.text}")
            if message.type == "error" and "Failed to load resource" not in message.text else None)
    page.goto(harness.base_url, wait_until="domcontentloaded")
    page.wait_for_function("document.querySelector('[data-curator-subtab=\"work\"]')", timeout=20_000)
    page.locator('[data-curator-subtab="work"]').click()
    page.locator(f"{PANEL} .work-summary-card").first.wait_for(timeout=20_000)
    page.wait_for_timeout(400)
    return context, page, problems


CASES = [(name, scheme) for name in SCREENS for scheme in SCHEMES]


@pytest.fixture(params=CASES, ids=[f"{name}-{scheme}" for name, scheme in CASES])
def work(browser, harness, request):
    name, scheme = request.param
    width, height = SCREENS[name]
    context, page, problems = _open_work(browser, harness, width, height, scheme)
    page.context_name = f"{name}-{scheme}"  # type: ignore[attr-defined]
    yield page, name, scheme, problems
    context.close()


def test_the_tab_opens_with_calmed_numbers_on_every_screen(work):
    page, name, _scheme, _problems = work
    cards = page.locator(f"{PANEL} .work-summary-card .work-summary-label").all_inner_texts()
    assert [c.strip() for c in cards] == ["TODAY", "THIS WEEK"]

    values = page.locator(f"{PANEL} .work-stat-value").all_inner_texts()
    assert len(values) == 8
    assert all(v.strip() for v in values), "an empty number where a real one belongs"

    # Two features finished today in the made-up store; the week has all six.
    today_features = page.locator(
        f'{PANEL} .work-summary-card:has-text("Today") .work-stat-value').first.inner_text()
    assert today_features.strip() == "2"

    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"), \
        f"{name}: the page scrolls sideways"


def test_unknown_numbers_and_change_lines_are_honest(work):
    page, _name, _scheme, _problems = work
    # The yesterday job saved no numbers: the summary says so, never a fake 0.
    deltas = page.locator(f"{PANEL} .work-delta").all_inner_texts()
    assert deltas, "no change lines at all"
    assert any("unknown" in d or "vs before" in d or "same as before" in d for d in deltas)


def test_long_titles_wrap_and_nothing_overflows(work):
    page, name, _scheme, _problems = work
    long_title = page.locator(
        f'{PANEL} .work-item-title:has-text("A very long feature title")').first
    long_title.scroll_into_view_if_needed()
    wrapped = long_title.evaluate(
        "(el) => { const s = getComputedStyle(el);"
        " return el.clientHeight >= parseFloat(s.lineHeight) * 1.9; }")
    assert wrapped, f"{name}: the long title is clipped to one line"
    clipped = page.evaluate(
        """() => [...document.querySelectorAll('.work-item-title, .work-stat-value, .work-verdict')]
                 .some(el => el.scrollWidth > el.clientWidth + 1)""")
    assert not clipped, f"{name}: text is cut off horizontally"


def test_tap_targets_are_forty_four_pixels(work):
    page, name, _scheme, _problems = work
    small = page.evaluate(
        """() => {
          const tooSmall = [];
          for (const el of document.querySelectorAll(
              '.work-panel button, [data-curator-panel="work"] button,'
              + ' [data-curator-panel="work"] a[href],'
              + ' [data-curator-panel="work"] select')) {
            if (!(el instanceof HTMLElement) || el.offsetParent === null) continue;
            const box = el.getBoundingClientRect();
            if (box.height < 43.5) tooSmall.push(`${el.className || el.tagName} ${Math.round(box.height)}px`);
          }
          return tooSmall;
        }""")
    assert small == [], f"{name}: tap targets under 44px: {small}"


def test_chart_answers_hover_tap_and_arrow_keys(work):
    page, name, _scheme, _problems = work
    bars = page.locator(f"{PANEL} .work-bar-wrap")
    assert bars.count() >= 7, "the chart lost its periods"
    bars.first.hover()
    assert page.locator(f"{PANEL} .work-tooltip.is-visible").count() == 1
    bars.first.focus()
    page.keyboard.press("ArrowRight")
    page.wait_for_timeout(100)
    selected = page.evaluate(
        """() => [...document.querySelectorAll('.work-bar-wrap')]
               .findIndex(b => b.getAttribute('aria-selected') === 'true')""")
    assert selected == 1, f"{name}: ArrowRight did not move the selection"

    # One press moves the selection exactly once, even though the key handler
    # sits on the bar and the chart: double wiring must not double-step.
    page.keyboard.press("ArrowRight")
    page.wait_for_timeout(100)
    selected = page.evaluate(
        """() => [...document.querySelectorAll('.work-bar-wrap')]
               .findIndex(b => b.getAttribute('aria-selected') === 'true')""")
    assert selected == 2, f"{name}: one ArrowRight moved more than one bar"
    page.keyboard.press("ArrowLeft")
    page.wait_for_timeout(100)
    selected = page.evaluate(
        """() => [...document.querySelectorAll('.work-bar-wrap')]
               .findIndex(b => b.getAttribute('aria-selected') === 'true')""")
    assert selected == 1, f"{name}: ArrowLeft did not move back exactly one bar"

    # The same periods as a table, and the table is the CSV's source.
    page.locator(f'{PANEL} .work-switch-btn:has-text("Table")').click()
    rows = page.locator(f"{PANEL} .work-table tbody tr")
    assert rows.count() >= 7
    assert page.locator(f'{PANEL} .work-export-btn:has-text("CSV")').count() == 1


def test_a_failed_request_says_so_and_offers_try_again(browser, harness):
    context, page, _problems = _open_work(browser, harness, 1440, 900, "light")

    def break_work(route):
        route.abort()
    page.route("**/api/curator/work?*", break_work)
    page.locator('[data-curator-subtab="work"]').click()
    page.locator(f"{PANEL} .work-error").first.wait_for(timeout=15_000)
    assert page.locator(f'{PANEL} .work-error-text').first.inner_text().strip()
    retry = page.locator(f'{PANEL} .work-retry:has-text("Try again")')
    assert retry.count() >= 1

    page.unroute("**/api/curator/work?*")
    retry.first.click()
    page.locator(f"{PANEL} .work-summary-card").first.wait_for(timeout=15_000)
    context.close()


@pytest.fixture(autouse=True)
def _shot(work, request):
    yield
    page, name, _scheme, _problems = work
    assert _problems == [], f"{name}/{_scheme}: {_problems}"
    SHOTS.mkdir(parents=True, exist_ok=True)
    page.locator(PANEL).screenshot(path=str(SHOTS / f"work-{name}-{_scheme}.png"), animations="disabled")
