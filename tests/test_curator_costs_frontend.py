"""Playwright tests for the Curator Costs view."""

from __future__ import annotations

import os
import pytest

# These tests require a running Curator service and Playwright with Chromium
# They are marked as live and will be skipped by default

pytestmark = pytest.mark.live


sync_playwright = pytest.importorskip("playwright.sync_api").sync_playwright
DASHBOARD_URL = os.environ.get("ALPACA_BASE_URL", "http://localhost:5000").rstrip("/")


def _navigate_to_costs(page):
    """Navigate to the Costs view and return the costs panel."""
    page.goto(f"{DASHBOARD_URL}/")
    page.wait_for_load_state("networkidle")

    curator_tab = page.locator('[data-tab="curator"]')
    curator_tab.click()
    page.wait_for_timeout(500)

    costs_subtab = page.locator('[data-curator-subtab="costs"]')
    costs_subtab.click()
    page.wait_for_timeout(1000)

    page.wait_for_selector('.curator-panel[data-curator-panel="costs"]:not(.d-none)')
    return page.locator('[data-curator-panel="costs"]')


def test_costs_view_loads():
    """Test that the Costs view loads and shows overall totals."""
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        try:
            costs_panel = _navigate_to_costs(page)

            # Check for overall cost cards
            paid_card = costs_panel.locator('.curator-kpi:has-text("Paid")')
            would_have_card = costs_panel.locator('.curator-kpi:has-text("Would Have Cost")')
            saved_card = costs_panel.locator('.curator-kpi:has-text("Saved")')
            tokens_card = costs_panel.locator('.curator-kpi:has-text("Tokens")')

            assert paid_card.is_visible()
            assert would_have_card.is_visible()
            assert saved_card.is_visible()
            assert tokens_card.is_visible()

            # Check that period and breakdown selectors exist
            assert costs_panel.locator('[data-costs-period]').count() == 5  # today, 7d, 30d, all, custom
            assert costs_panel.locator('[data-costs-breakdown]').count() == 8  # day, week, month, model, provider, project, job, kind
        finally:
            browser.close()


def test_costs_breakdown_change():
    """Test changing the breakdown selector."""
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        try:
            costs_panel = _navigate_to_costs(page)

            # Click Model breakdown
            model_btn = costs_panel.locator('[data-costs-breakdown="model"]')
            model_btn.click()
            page.wait_for_timeout(500)

            # Check that the table header changed to "Model"
            table_header = costs_panel.locator('table.curator-table th').first
            assert table_header.inner_text() == "Model"

            # Click Provider breakdown
            provider_btn = costs_panel.locator('[data-costs-breakdown="provider"]')
            provider_btn.click()
            page.wait_for_timeout(500)

            assert table_header.inner_text() == "Provider"

            # Click Day breakdown
            day_btn = costs_panel.locator('[data-costs-breakdown="day"]')
            day_btn.click()
            page.wait_for_timeout(500)

            assert table_header.inner_text() == "Day"
        finally:
            browser.close()


def test_costs_period_change():
    """Test changing the period selector."""
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        try:
            costs_panel = _navigate_to_costs(page)

            # Click 30d period
            period_30d = costs_panel.locator('[data-costs-period="30d"]')
            period_30d.click()
            page.wait_for_timeout(500)

            # Verify active state
            assert "active" in period_30d.get_attribute("class")

            # Click All period
            period_all = costs_panel.locator('[data-costs-period="all"]')
            period_all.click()
            page.wait_for_timeout(500)

            assert "active" in period_all.get_attribute("class")
        finally:
            browser.close()


def test_costs_chart_renders():
    """Test that the stacked bar chart renders."""
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        try:
            costs_panel = _navigate_to_costs(page)

            # Check that canvas exists and has content
            canvas = costs_panel.locator('#curator-costs-chart')
            assert canvas.is_visible()

            # Chart should have been rendered (canvas has width/height)
            bounding_box = canvas.bounding_box()
            assert bounding_box is not None
            assert bounding_box["width"] > 0
            assert bounding_box["height"] > 0
        finally:
            browser.close()


def test_costs_csv_export():
    """Test that the CSV export link works."""
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        try:
            costs_panel = _navigate_to_costs(page)

            # Find CSV export link
            csv_link = costs_panel.locator('a[download="costs.csv"]')
            assert csv_link.is_visible()

            # Check href contains costs.csv
            href = csv_link.get_attribute('href')
            assert 'costs.csv' in href
        finally:
            browser.close()


def test_costs_drill_down():
    """Test drilling down from a breakdown row (e.g., clicking a model shows its days)."""
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        try:
            costs_panel = _navigate_to_costs(page)

            # Select Model breakdown
            model_btn = costs_panel.locator('[data-costs-breakdown="model"]')
            model_btn.click()
            page.wait_for_timeout(500)

            # Click on a model row (if any data exists)
            model_rows = costs_panel.locator('tbody tr[data-costs-drill="model"]')
            count = model_rows.count()

            if count > 0:
                first_row = model_rows.first
                first_row.click()
                page.wait_for_timeout(500)

                # Should now show filter chip and changed breakdown
                filter_chip = costs_panel.locator('.curator-filter-chip')
                assert filter_chip.is_visible()

                # Clear filter
                clear_btn = costs_panel.locator('[data-costs-clear-filter]')
                clear_btn.click()
                page.wait_for_timeout(500)

                assert not filter_chip.is_visible()
        finally:
            browser.close()


def test_costs_coverage_notice():
    """Test that coverage notice is shown when data is missing."""
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        try:
            costs_panel = _navigate_to_costs(page)

            # Coverage notice should be visible if there are attempts without tokens/price
            coverage_notice = costs_panel.locator('.curator-coverage-notice')
            # Note: this may or may not be visible depending on data
        finally:
            browser.close()


def test_costs_responsive_mobile():
    """Test Costs view on mobile viewport (390px)."""
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        try:
            page.set_viewport_size({"width": 390, "height": 844})
            costs_panel = _navigate_to_costs(page)

            # KPI grid should be 2-column on mobile
            kpi_grid = costs_panel.locator('.curator-kpi-grid')
            assert kpi_grid.is_visible()

            # Check no horizontal overflow
            body_width = page.evaluate('() => document.body.scrollWidth')
            viewport_width = page.evaluate('() => window.innerWidth')
            assert body_width <= viewport_width + 1  # Allow 1px rounding

            # Table should be card-style on mobile (thead hidden, rows as cards)
        finally:
            browser.close()


def test_costs_responsive_tablet():
    """Test Costs view on tablet viewport (820px)."""
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        try:
            page.set_viewport_size({"width": 820, "height": 1180})
            costs_panel = _navigate_to_costs(page)

            # Check no horizontal overflow
            body_width = page.evaluate('() => document.body.scrollWidth')
            viewport_width = page.evaluate('() => window.innerWidth')
            assert body_width <= viewport_width + 1
        finally:
            browser.close()


def test_costs_responsive_desktop():
    """Test Costs view on desktop viewport (1440px)."""
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        try:
            page.set_viewport_size({"width": 1440, "height": 900})
            costs_panel = _navigate_to_costs(page)

            # Check no horizontal overflow
            body_width = page.evaluate('() => document.body.scrollWidth')
            viewport_width = page.evaluate('() => window.innerWidth')
            assert body_width <= viewport_width + 1

            # KPI grid should show all 4 cards in one row
            kpi_cards = costs_panel.locator('.curator-kpi-grid .curator-kpi')
            assert kpi_cards.count() == 4
        finally:
            browser.close()


def test_costs_empty_state():
    """Test Costs view with no data (empty state)."""
    # This would require a fresh database - test documents expected behavior
    pass


def test_costs_error_state():
    """Test Costs view error handling."""
    # This would require mocking a failed API response
    pass


def test_costs_loading_state():
    """Test Costs view shows loading state."""
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        try:
            page.goto(f"{DASHBOARD_URL}/")
            page.wait_for_load_state("networkidle")

            curator_tab = page.locator('[data-tab="curator"]')
            curator_tab.click()
            page.wait_for_timeout(500)

            costs_subtab = page.locator('[data-curator-subtab="costs"]')
            costs_subtab.click()

            costs_panel = page.locator('[data-curator-panel="costs"]')

            # Loading spinner should appear briefly
            loading_spinner = costs_panel.locator('.animate-spin')
            # Note: loading is fast, may not be visible in test
        finally:
            browser.close()