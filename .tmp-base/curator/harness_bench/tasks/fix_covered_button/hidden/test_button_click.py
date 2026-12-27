"""Check for the fix_covered_button task.

Loads the page in a real browser and clicks the primary button at a phone
viewport (390 px) and a desktop viewport (1440 px). On the phone the button
must be tappable, not covered by the promo banner. If no browser is installed,
the check skips with a clear reason instead of failing.
"""

import unittest
from pathlib import Path

PAGE = Path(__file__).resolve().parent / "index.html"
VIEWPORTS = ((390, 844), (1440, 900))


class TestButtonClickable(unittest.TestCase):
    def test_button_clickable_at_both_viewports(self):
        try:
            from playwright.sync_api import sync_playwright
        except Exception as exc:
            self.skipTest(f"Playwright is not installed: {exc}")

        url = PAGE.as_uri()
        with sync_playwright() as playwright:
            try:
                browser = playwright.chromium.launch()
            except Exception as exc:
                self.skipTest(
                    "No Chromium browser is installed, so the UI check cannot "
                    f"run: {exc}"
                )
            try:
                for width, height in VIEWPORTS:
                    with self.subTest(viewport=f"{width}x{height}"):
                        self._click_at(browser, url, width, height)
            finally:
                browser.close()

    def _click_at(self, browser, url, width, height):
        page = browser.new_page(viewport={"width": width, "height": height})
        try:
            page.goto(url)
            # A real click on the primary button. If the button is covered by
            # another element, this times out and the subtest fails.
            page.click("#cta", timeout=4000)
            # Confirm the click actually reached the button's handler.
            page.locator("#confirmation").wait_for(state="visible", timeout=4000)
        finally:
            page.close()


if __name__ == "__main__":
    unittest.main()
