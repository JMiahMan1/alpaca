"""The Costs screen in a real browser, against a running dashboard.

Marked ``live``: they need the dashboard and Chromium, so they are skipped by
default. Point ``ALPACA_BASE_URL`` at the dashboard to run them.
"""

from __future__ import annotations

import os

import pytest

pytestmark = pytest.mark.live
sync_playwright = pytest.importorskip("playwright.sync_api").sync_playwright
DASHBOARD_URL = os.environ.get("ALPACA_BASE_URL", "http://localhost:5000").rstrip("/")
PANEL = '[data-curator-panel="costs"]'
SCREENS = {"phone": (390, 844), "tablet": (820, 1180), "desktop": (1440, 900)}


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as p:
        chromium = p.chromium.launch()
        yield chromium
        chromium.close()


@pytest.fixture(params=SCREENS)
def costs(browser, request):
    width, height = SCREENS[request.param]
    page = browser.new_page(viewport={"width": width, "height": height})
    errors: list[str] = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(f"{DASHBOARD_URL}/", wait_until="domcontentloaded")
    page.wait_for_function("document.querySelector('[data-tab=\"curator\"]')")
    page.wait_for_timeout(800)
    page.evaluate("document.querySelector('[data-tab=\"curator\"]').click()")
    page.locator('[data-curator-subtab="costs"]').click(timeout=30_000)
    page.locator(f"{PANEL} .curator-costs-kpis").wait_for(timeout=15_000)
    yield page
    page.close()
    assert errors == []


def _press(page, selector: str) -> None:
    page.locator(f"{PANEL} {selector}").first.evaluate("button => button.click()")
    page.locator(f'{PANEL}:not([aria-busy="true"])').wait_for(timeout=20_000)


def test_the_numbers_the_chart_and_the_choices_are_there_and_fit(costs):
    labels = costs.locator(f"{PANEL} .curator-kpi-label").all_inner_texts()
    assert [label.lower() for label in labels] == [
        "saved", "would have cost", "paid", "tokens", "saved today", "saved this week",
    ]
    assert costs.locator("[data-costs-period]").count() == 5
    assert costs.locator("[data-costs-breakdown]").count() == 8
    assert costs.evaluate("document.documentElement.scrollWidth <= innerWidth + 1")
    painted = costs.evaluate(
        "() => { const c = document.getElementById('curator-costs-chart');"
        " return c.getContext('2d').getImageData(0, 0, c.width, c.height).data.some(v => v > 0); }"
    )
    assert painted, "the chart is empty"


def test_every_breakdown_names_its_rows(costs):
    for breakdown in ("model", "provider", "project", "job", "kind", "week", "month", "day"):
        _press(costs, f'[data-costs-breakdown="{breakdown}"]')
        assert costs.locator(f'{PANEL} th [data-sort="group"]').text_content().strip().lower().startswith(breakdown)
        assert costs.locator(f"{PANEL} .curator-costs-name").first.inner_text().strip()


def test_a_day_opens_its_models_and_a_model_its_days(costs):
    _press(costs, "[data-costs-drill]")
    assert costs.locator('[data-costs-breakdown="model"]').get_attribute("aria-pressed") == "true"
    assert costs.locator("[data-costs-from]").input_value() == costs.locator("[data-costs-to]").input_value()

    _press(costs, "[data-costs-drill]")
    assert costs.locator(f"{PANEL} .curator-filter-chip").is_visible()
    assert costs.locator(f"{PANEL} tbody tr").count() == 1

    _press(costs, "[data-costs-clear-filter]")
    assert costs.locator(f"{PANEL} .curator-filter-chip").count() == 0


def test_a_long_list_is_short_until_asked(costs):
    _press(costs, '[data-costs-period="all"]')
    _press(costs, '[data-costs-breakdown="model"]')
    if costs.locator("[data-costs-more]").count():
        assert costs.locator(f"{PANEL} tbody tr").count() == 12
        _press(costs, "[data-costs-more]")
        assert costs.locator(f"{PANEL} tbody tr").count() > 12


def test_a_saved_link_opens_the_same_view(browser):
    page = browser.new_page()
    page.goto(f"{DASHBOARD_URL}/#costs?period=all&breakdown=model", wait_until="domcontentloaded")
    page.locator(f"{PANEL} .curator-costs-kpis").wait_for(timeout=30_000)
    assert page.locator('[data-costs-period="all"]').get_attribute("aria-pressed") == "true"
    assert page.locator('[data-costs-breakdown="model"]').get_attribute("aria-pressed") == "true"

    page.locator(f'{PANEL}:not([aria-busy="true"])').wait_for(timeout=20_000)
    page.evaluate("location.hash = '#costs?period=30d&breakdown=kind'")
    page.locator('[data-costs-breakdown="kind"][aria-pressed="true"]').wait_for(timeout=15_000)

    page.locator('[data-curator-subtab="jobs"]').click()
    assert page.evaluate("location.hash") == "#curator"
    page.close()


def test_the_top_tile_shows_everything_ever_saved_not_only_the_open_jobs(costs):
    overall = costs.evaluate("fetch('/api/curator/costs').then(answer => answer.json())")["overall"]
    assert overall["saved_usd"] > 0
    tile = costs.locator(".curator-kpi", has_text="Est. Cloud Saved").first.inner_text()
    shown = float(tile.split("$")[1].split()[0].replace(",", ""))
    assert abs(shown - overall["saved_usd"]) < 1 + overall["saved_usd"] * 0.02
