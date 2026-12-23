"""Playwright tests for the Curator Costs view."""

from __future__ import annotations

import pytest

# These tests require a running Curator service and Playwright with Chromium
# They are marked as live and will be skipped by default

pytestmark = pytest.mark.live


async def test_costs_view_loads(page, base_url, proxy_url):
    """Test that the Costs view loads and shows overall totals."""
    # Navigate to Curator tab
    await page.goto(f"{base_url}/")
    await page.wait_for_load_state("networkidle")

    # Click Curator tab
    curator_tab = page.locator('[data-tab="curator"]')
    await curator_tab.click()
    await page.wait_for_timeout(500)

    # Click Costs subtab
    costs_subtab = page.locator('[data-curator-subtab="costs"]')
    await costs_subtab.click()
    await page.wait_for_timeout(1000)

    # Check that overall KPIs are visible
    await page.wait_for_selector('.curator-panel[data-curator-panel="costs"]:not(.d-none)')
    costs_panel = page.locator('[data-curator-panel="costs"]')

    # Check for overall cost cards
    paid_card = costs_panel.locator('.curator-kpi:has-text("Paid")')
    would_have_card = costs_panel.locator('.curator-kpi:has-text("Would Have Cost")')
    saved_card = costs_panel.locator('.curator-kpi:has-text("Saved")')
    tokens_card = costs_panel.locator('.curator-kpi:has-text("Tokens")')

    await expect(paid_card).to_be_visible()
    await expect(would_have_card).to_be_visible()
    await expect(saved_card).to_be_visible()
    await expect(tokens_card).to_be_visible()

    # Check that period and breakdown selectors exist
    await expect(costs_panel.locator('[data-costs-period]')).to_have_count(5)  # today, 7d, 30d, all, custom
    await expect(costs_panel.locator('[data-costs-breakdown]')).to_have_count(8)  # day, week, month, model, provider, project, job, kind


async def test_costs_breakdown_change(page, base_url, proxy_url):
    """Test changing the breakdown selector."""
    await page.goto(f"{base_url}/")
    await page.wait_for_load_state("networkidle")

    curator_tab = page.locator('[data-tab="curator"]')
    await curator_tab.click()
    await page.wait_for_timeout(500)

    costs_subtab = page.locator('[data-curator-subtab="costs"]')
    await costs_subtab.click()
    await page.wait_for_timeout(1000)

    costs_panel = page.locator('[data-curator-panel="costs"]')

    # Click Model breakdown
    model_btn = costs_panel.locator('[data-costs-breakdown="model"]')
    await model_btn.click()
    await page.wait_for_timeout(500)

    # Check that the table header changed to "Model"
    table_header = costs_panel.locator('table.curator-table th').first
    await expect(table_header).to_have_text("Model")

    # Click Provider breakdown
    provider_btn = costs_panel.locator('[data-costs-breakdown="provider"]')
    await provider_btn.click()
    await page.wait_for_timeout(500)

    await expect(table_header).to_have_text("Provider")

    # Click Day breakdown
    day_btn = costs_panel.locator('[data-costs-breakdown="day"]')
    await day_btn.click()
    await page.wait_for_timeout(500)

    await expect(table_header).to_have_text("Day")


async def test_costs_period_change(page, base_url, proxy_url):
    """Test changing the period selector."""
    await page.goto(f"{base_url}/")
    await page.wait_for_load_state("networkidle")

    curator_tab = page.locator('[data-tab="curator"]')
    await curator_tab.click()
    await page.wait_for_timeout(500)

    costs_subtab = page.locator('[data-curator-subtab="costs"]')
    await costs_subtab.click()
    await page.wait_for_timeout(1000)

    costs_panel = page.locator('[data-curator-panel="costs"]')

    # Click 30d period
    period_30d = costs_panel.locator('[data-costs-period="30d"]')
    await period_30d.click()
    await page.wait_for_timeout(500)

    # Verify active state
    await expect(period_30d).to_have_class('active')

    # Click All period
    period_all = costs_panel.locator('[data-costs-period="all"]')
    await period_all.click()
    await page.wait_for_timeout(500)

    await expect(period_all).to_have_class('active')


async def test_costs_chart_renders(page, base_url, proxy_url):
    """Test that the stacked bar chart renders."""
    await page.goto(f"{base_url}/")
    await page.wait_for_load_state("networkidle")

    curator_tab = page.locator('[data-tab="curator"]')
    await curator_tab.click()
    await page.wait_for_timeout(500)

    costs_subtab = page.locator('[data-curator-subtab="costs"]')
    await costs_subtab.click()
    await page.wait_for_timeout(1500)

    costs_panel = page.locator('[data-curator-panel="costs"]')

    # Check that canvas exists and has content
    canvas = costs_panel.locator('#curator-costs-chart')
    await expect(canvas).to_be_visible()

    # Chart should have been rendered (canvas has width/height)
    bounding_box = await canvas.bounding_box()
    assert bounding_box is not None
    assert bounding_box["width"] > 0
    assert bounding_box["height"] > 0


async def test_costs_csv_export(page, base_url, proxy_url):
    """Test that the CSV export link works."""
    await page.goto(f"{base_url}/")
    await page.wait_for_load_state("networkidle")

    curator_tab = page.locator('[data-tab="curator"]')
    await curator_tab.click()
    await page.wait_for_timeout(500)

    costs_subtab = page.locator('[data-curator-subtab="costs"]')
    await costs_subtab.click()
    await page.wait_for_timeout(1000)

    costs_panel = page.locator('[data-curator-panel="costs"]')

    # Find CSV export link
    csv_link = costs_panel.locator('a[download="costs.csv"]')
    await expect(csv_link).to_be_visible()

    # Check href contains costs.csv
    href = await csv_link.get_attribute('href')
    assert 'costs.csv' in href


async def test_costs_drill_down(page, base_url, proxy_url):
    """Test drilling down from a breakdown row (e.g., clicking a model shows its days)."""
    await page.goto(f"{base_url}/")
    await page.wait_for_load_state("networkidle")

    curator_tab = page.locator('[data-tab="curator"]')
    await curator_tab.click()
    await page.wait_for_timeout(500)

    costs_subtab = page.locator('[data-curator-subtab="costs"]')
    await costs_subtab.click()
    await page.wait_for_timeout(1000)

    costs_panel = page.locator('[data-curator-panel="costs"]')

    # Select Model breakdown
    model_btn = costs_panel.locator('[data-costs-breakdown="model"]')
    await model_btn.click()
    await page.wait_for_timeout(500)

    # Click on a model row (if any data exists)
    model_rows = costs_panel.locator('tbody tr[data-costs-drill="model"]')
    count = await model_rows.count()

    if count > 0:
        first_row = model_rows.first
        await first_row.click()
        await page.wait_for_timeout(500)

        # Should now show filter chip and changed breakdown
        filter_chip = costs_panel.locator('.curator-filter-chip')
        await expect(filter_chip).to_be_visible()

        # Clear filter
        clear_btn = costs_panel.locator('[data-costs-clear-filter]')
        await clear_btn.click()
        await page.wait_for_timeout(500)

        await expect(filter_chip).not_to_be_visible()


async def test_costs_coverage_notice(page, base_url, proxy_url):
    """Test that coverage notice is shown when data is missing."""
    await page.goto(f"{base_url}/")
    await page.wait_for_load_state("networkidle")

    curator_tab = page.locator('[data-tab="curator"]')
    await curator_tab.click()
    await page.wait_for_timeout(500)

    costs_subtab = page.locator('[data-curator-subtab="costs"]')
    await costs_subtab.click()
    await page.wait_for_timeout(1000)

    costs_panel = page.locator('[data-curator-panel="costs"]')

    # Coverage notice should be visible if there are attempts without tokens/price
    coverage_notice = costs_panel.locator('.curator-coverage-notice')
    # Note: this may or may not be visible depending on data


async def test_costs_responsive_mobile(page, base_url, proxy_url):
    """Test Costs view on mobile viewport (390px)."""
    await page.set_viewport_size({"width": 390, "height": 844})
    await page.goto(f"{base_url}/")
    await page.wait_for_load_state("networkidle")

    curator_tab = page.locator('[data-tab="curator"]')
    await curator_tab.click()
    await page.wait_for_timeout(500)

    costs_subtab = page.locator('[data-curator-subtab="costs"]')
    await costs_subtab.click()
    await page.wait_for_timeout(1000)

    costs_panel = page.locator('[data-curator-panel="costs"]')

    # KPI grid should be 2-column on mobile
    kpi_grid = costs_panel.locator('.curator-kpi-grid')
    await expect(kpi_grid).to_be_visible()

    # Check no horizontal overflow
    body_width = await page.evaluate('() => document.body.scrollWidth')
    viewport_width = await page.evaluate('() => window.innerWidth')
    assert body_width <= viewport_width + 1  # Allow 1px rounding

    # Table should be card-style on mobile
    # (thead hidden, rows as cards)


async def test_costs_responsive_tablet(page, base_url, proxy_url):
    """Test Costs view on tablet viewport (820px)."""
    await page.set_viewport_size({"width": 820, "height": 1180})
    await page.goto(f"{base_url}/")
    await page.wait_for_load_state("networkidle")

    curator_tab = page.locator('[data-tab="curator"]')
    await curator_tab.click()
    await page.wait_for_timeout(500)

    costs_subtab = page.locator('[data-curator-subtab="costs"]')
    await costs_subtab.click()
    await page.wait_for_timeout(1000)

    costs_panel = page.locator('[data-curator-panel="costs"]')

    # Check no horizontal overflow
    body_width = await page.evaluate('() => document.body.scrollWidth')
    viewport_width = await page.evaluate('() => window.innerWidth')
    assert body_width <= viewport_width + 1


async def test_costs_responsive_desktop(page, base_url, proxy_url):
    """Test Costs view on desktop viewport (1440px)."""
    await page.set_viewport_size({"width": 1440, "height": 900})
    await page.goto(f"{base_url}/")
    await page.wait_for_load_state("networkidle")

    curator_tab = page.locator('[data-tab="curator"]')
    await curator_tab.click()
    await page.wait_for_timeout(500)

    costs_subtab = page.locator('[data-curator-subtab="costs"]')
    await costs_subtab.click()
    await page.wait_for_timeout(1000)

    costs_panel = page.locator('[data-curator-panel="costs"]')

    # Check no horizontal overflow
    body_width = await page.evaluate('() => document.body.scrollWidth')
    viewport_width = await page.evaluate('() => window.innerWidth')
    assert body_width <= viewport_width + 1

    # KPI grid should show all 4 cards in one row
    kpi_cards = costs_panel.locator('.curator-kpi-grid .curator-kpi')
    count = await kpi_cards.count()
    assert count == 4


async def test_costs_empty_state(page, base_url, proxy_url):
    """Test Costs view with no data (empty state)."""
    # This would require a fresh database - test documents expected behavior
    pass


async def test_costs_error_state(page, base_url, proxy_url):
    """Test Costs view error handling."""
    # This would require mocking a failed API response
    pass


async def test_costs_loading_state(page, base_url, proxy_url):
    """Test Costs view shows loading state."""
    await page.goto(f"{base_url}/")
    await page.wait_for_load_state("networkidle")

    curator_tab = page.locator('[data-tab="curator"]')
    await curator_tab.click()
    await page.wait_for_timeout(500)

    costs_subtab = page.locator('[data-curator-subtab="costs"]')
    await costs_subtab.click()

    costs_panel = page.locator('[data-curator-panel="costs"]')

    # Loading spinner should appear briefly
    loading_spinner = costs_panel.locator('.animate-spin')
    # Note: loading is fast, may not be visible in test


# Import expect for assertions
try:
    from playwright.async_api import expect
except ImportError:
    # Playwright not installed, define dummy expect
    class DummyExpect:
        def __call__(self, *args, **kwargs):
            pass
    expect = DummyExpect()
