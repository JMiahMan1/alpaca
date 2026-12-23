import asyncio
from playwright.async_api import async_playwright


async def test_responsive_layout():
    """Test that layout is responsive - row on desktop, column on mobile."""
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        
        # Test desktop viewport
        context = await browser.new_context(viewport={"width": 1440, "height": 900})
        page = await context.new_page()
        
        import os
        base_path = os.path.dirname(os.path.abspath(__file__))
        await page.goto(f"file://{base_path}/index.html")
        
        card1 = page.locator("#card-1")
        card2 = page.locator("#card-2")
        await card1.wait_for()
        await card2.wait_for()
        
        # Get bounding boxes
        box1 = await card1.bounding_box()
        box2 = await card2.bounding_box()
        
        print(f"Desktop card1: {box1}")
        print(f"Desktop card2: {box2}")
        
        # On desktop: card1 right edge should be < card2 left edge (side by side)
        assert box1["x"] + box1["width"] < box2["x"], f"Desktop: cards should be side by side. card1 right={box1['x']+box1['width']}, card2 left={box2['x']}"
        
        await context.close()
        
        # Test mobile viewport
        context = await browser.new_context(viewport={"width": 390, "height": 844})
        page = await context.new_page()
        
        await page.goto(f"file://{base_path}/index.html")
        
        card1 = page.locator("#card-1")
        card2 = page.locator("#card-2")
        await card1.wait_for()
        await card2.wait_for()
        
        box1 = await card1.bounding_box()
        box2 = await card2.bounding_box()
        
        print(f"Mobile card1: {box1}")
        print(f"Mobile card2: {box2}")
        
        # On mobile: card1 bottom edge should be < card2 top edge (stacked)
        assert box1["y"] + box1["height"] < box2["y"], f"Mobile: cards should be stacked. card1 bottom={box1['y']+box1['height']}, card2 top={box2['y']}"
        
        await context.close()
        await browser.close()
        
        print("All tests passed!")


if __name__ == "__main__":
    asyncio.run(test_responsive_layout())