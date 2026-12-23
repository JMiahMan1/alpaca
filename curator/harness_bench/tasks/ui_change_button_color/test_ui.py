import asyncio
from playwright.async_api import async_playwright


async def test_button_hover():
    """Test that button changes color on hover in both desktop and mobile viewports."""
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        
        # Test desktop viewport
        context = await browser.new_context(viewport={"width": 1440, "height": 900})
        page = await context.new_page()
        
        # Load the page
        import os
        base_path = os.path.dirname(os.path.abspath(__file__))
        await page.goto(f"file://{base_path}/index.html")
        
        button = page.locator("#test-button")
        await button.wait_for()
        
        # Get initial background color
        initial_color = await button.evaluate("el => getComputedStyle(el).backgroundColor")
        print(f"Desktop initial color: {initial_color}")
        
        # Hover over button
        await button.hover()
        await page.wait_for_timeout(100)  # Wait for transition
        
        # Get hover background color
        hover_color = await button.evaluate("el => getComputedStyle(el).backgroundColor")
        print(f"Desktop hover color: {hover_color}")
        
        # Expected color: rgb(37, 99, 235) which is #2563eb
        expected_color = "rgb(37, 99, 235)"
        assert hover_color == expected_color, f"Expected {expected_color}, got {hover_color}"
        
        await context.close()
        
        # Test mobile viewport
        context = await browser.new_context(viewport={"width": 390, "height": 844})
        page = await context.new_page()
        
        await page.goto(f"file://{base_path}/index.html")
        
        button = page.locator("#test-button")
        await button.wait_for()
        
        # Hover over button (on mobile this simulates touch)
        await button.hover()
        await page.wait_for_timeout(100)
        
        hover_color_mobile = await button.evaluate("el => getComputedStyle(el).backgroundColor")
        print(f"Mobile hover color: {hover_color_mobile}")
        
        assert hover_color_mobile == expected_color, f"Expected {expected_color}, got {hover_color_mobile}"
        
        await context.close()
        await browser.close()
        
        print("All tests passed!")


if __name__ == "__main__":
    asyncio.run(test_button_hover())