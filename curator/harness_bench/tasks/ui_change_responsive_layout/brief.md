# Make Layout Responsive

You are given a simple HTML page with a card layout. The task is to make the layout responsive - it should show cards in a row on desktop and stack vertically on mobile.

## Files
- `index.html` - Main HTML page with card layout
- `styles.css` - CSS file to modify
- `test_ui.py` - Playwright test that verifies the responsive behavior

## Task
Modify `styles.css` to make the card container responsive:
- On desktop (>= 768px): cards should be in a horizontal row (flex-direction: row)
- On mobile (< 768px): cards should stack vertically (flex-direction: column)

The test checks this by:
1. Loading the page in desktop viewport (1440x900)
2. Verifying cards are side by side (first card's right edge < second card's left edge)
3. Loading the page in mobile viewport (390x844)
4. Verifying cards are stacked (first card's bottom edge < second card's top edge)

Do not modify `index.html` or `test_ui.py`.

The test will run in both desktop (1440x900) and mobile (390x844) viewports.