# Fix the Button That Is Covered on a Phone

You are given a single-page signup screen. On a phone-sized screen the primary
"Create your account" button cannot be tapped, because a promo banner is stacked
on top of it. On a desktop-sized screen the banner is hidden and the button
works fine.

## Files
- `index.html` - The page (HTML, CSS, and a little JavaScript in one file)
- `test_button_click.py` - A check that loads the page in a real browser and
  clicks the button at a 390 px phone viewport and a 1440 px desktop viewport

## Task
Fix `index.html` so the primary button can be clicked on a phone-sized screen,
while keeping the page usable and the promo banner present. The button must be
reachable at both the 390 px and the 1440 px viewports.

Do not modify the check file. The check clicks the button for real at both
viewport sizes and requires the confirmation message to appear after the click.
If no browser is installed the check skips with a clear reason.