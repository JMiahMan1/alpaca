# Change Button Color on Hover

You are given a simple HTML page with a button. The task is to make the button change color when hovered.

## Files
- `index.html` - Main HTML page with a button
- `styles.css` - CSS file to modify
- `test_ui.py` - Playwright test that verifies the hover behavior

## Task
Modify `styles.css` to make the button change its background color to `#2563eb` (blue-600) when hovered. The test checks this by:
1. Loading the page
2. Getting the button's initial background color
3. Hovering over the button
4. Verifying the background color changes to the expected value

Do not modify `index.html` or `test_ui.py`.

The test will run in both desktop (1440x900) and mobile (390x844) viewports.