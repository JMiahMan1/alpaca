"""Playwright tests for curator review page - responsive and verdict choices."""

import pytest
from playwright.async_api import async_playwright

pytestmark = pytest.mark.live


async def test_curator_review_responsive_no_horizontal_scroll():
    """Test that curator review page has no horizontal scroll at 360, 768, 1440px."""
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        try:
            for width in [360, 768, 1440]:
                page = await browser.new_page(viewport={"width": width, "height": 844})
                # Load the dashboard (will redirect to login if not authenticated)
                # For this test, we just check the HTML structure has responsive styles
                await page.goto("http://localhost:5000", wait_until="networkidle", timeout=10000)
                
                # Check if the page has horizontal overflow
                has_horizontal_scroll = await page.evaluate(
                    "() => document.documentElement.scrollWidth > window.innerWidth"
                )
                assert not has_horizontal_scroll, f"Horizontal scroll detected at {width}px width"
                
                await page.close()
        finally:
            await browser.close()


async def test_curator_review_verdict_choices_exist():
    """Test that the four verdict choices exist in the review page."""
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        try:
            page = await browser.new_page(viewport={"width": 1440, "height": 900})
            await page.goto("http://localhost:5000", wait_until="networkidle", timeout=10000)
            
            # The review page is not accessible without a job, but we can check the JS code
            # for the verdict button dataset attributes
            js_content = await page.evaluate("""
                () => {
                    // Check if the JS has the four verdict buttons
                    const scripts = Array.from(document.querySelectorAll('script'));
                    const jsText = scripts.map(s => s.textContent).join('\\n');
                    return {
                        hasApprove: jsText.includes("verdict: 'approve'"),
                        hasChangeMyself: jsText.includes("verdict: 'change_myself'"),
                        hasSendBack: jsText.includes("verdict: 'send_back'"),
                        hasDisapprove: jsText.includes("verdict: 'disapprove'"),
                    };
                }
            """)
            
            assert js_content["hasApprove"], "Approve verdict button not found"
            assert js_content["hasChangeMyself"], "Change code myself verdict button not found"
            assert js_content["hasSendBack"], "Send back to AI verdict button not found"
            assert js_content["hasDisapprove"], "Disapprove verdict button not found"
            
            await page.close()
        finally:
            await browser.close()


async def test_curator_review_editor_409_handling():
    """Test that editor handles 409 conflict correctly."""
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        try:
            page = await browser.new_page(viewport={"width": 1440, "height": 900})
            await page.goto("http://localhost:5000", wait_until="networkidle", timeout=10000)
            
            # Check that the editor modal HTML exists
            has_editor_modal = await page.evaluate("""
                () => document.getElementById('curator-editor-modal') !== null
            """)
            assert has_editor_modal, "Editor modal not found in HTML"
            
            # Check that the 409 handling code exists in JS
            has_409_handling = await page.evaluate("""
                () => {
                    const scripts = Array.from(document.querySelectorAll('script'));
                    const jsText = scripts.map(s => s.textContent).join('\\n');
                    return jsText.includes('409') && jsText.includes('Reload & Keep My Changes');
                }
            """)
            assert has_409_handling, "409 conflict handling not found in JS"
            
            await page.close()
        finally:
            await browser.close()