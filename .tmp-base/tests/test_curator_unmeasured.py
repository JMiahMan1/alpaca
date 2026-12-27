"""A layout test that opens tabs without measuring them goes back to the worker."""

from __future__ import annotations

from curator.unmeasured import unmeasured_steps

HEAD = """import { findCutText } from '../fixtures/cutText';
async function open(page) { await page.goto('/garden'); }
async function look(page, where) {
  const found = await page.evaluate(findCutText, 'main');
  expect(found).toEqual([]);
}
"""
PATH = "services/ui/e2e/layout/garden-labels.spec.ts"


def _says(body: str, old: str | None = None) -> list[str]:
    return unmeasured_steps({PATH: (old, HEAD + body)})


def test_tabs_opened_in_a_row_and_measured_once() -> None:
    clicks = "".join(f"  await page.getByRole('tab', {{ name: '{n}' }}).click();\n" for n in ("Plants", "Plan", "Seeds"))
    assert "measures only the last one" in _says(f"test('all', async ({{ page }}) => {{\n{clicks}  await look(page, 'x');\n}});")[0]


def test_a_loop_that_opens_and_never_looks() -> None:
    body = """test('all', async ({ page }) => {
  for (const tab of ['read', 'today', 'play']) {
    await page.getByTestId(`bible-tab-${tab}`).click();
  }
  await look(page, 'bible');
});"""
    assert "measures only the last one" in _says(body)[0]


def test_a_loop_that_only_names_the_picture() -> None:
    body = """const TABS = ['day', 'week', 'month'];
test('all', async ({ page }) => {
  for (const tab of TABS) {
    await open(page);
    await look(page, `calendar ${tab}`);
  }
});"""
    assert "uses it only for the name" in _says(body)[0]
    # An argument the helper does not take opens nothing either.
    assert "uses it only for the name" in _says(body.replace("open(page)", "open(page, tab)"))[0]


def test_a_missing_button_must_not_be_skipped() -> None:
    body = """test('one', async ({ page }) => {
  const day = page.getByRole('button', { name: 'Day' });
  if (await day.count()) await day.click();
  await look(page, 'day');
});"""
    assert "skips a step" in _says(body)[0]
    assert _says(body, old=HEAD + body) == []  # it was like that before this job


def test_good_tests_are_left_alone() -> None:
    good = """test('all', async ({ page }) => {
  for (const tab of ['read', 'today', 'play']) {
    await page.goto(`/bible?tab=${tab}`);
    await look(page, `bible ${tab}`);
  }
  for (const zoom of [1, 1.2, 1.3]) {
    await enlarge(page, zoom);
    await look(page, `bible ${zoom}`);
  }
  await page.getByRole('tab', { name: 'A' }).click();
  await look(page, 'a');
  await page.getByRole('tab', { name: 'B' }).click();
  await look(page, 'b');
  await page.getByRole('tab', { name: 'C' }).click();
  await look(page, 'c');
});"""
    assert _says(good) == []
    # A test that measures nothing is no layout test.
    assert unmeasured_steps({PATH: (None, "await page.goto('/a');" * 5)}) == []
    assert unmeasured_steps({PATH: ("x", None), "a/b.ts": (None, HEAD)}) == []


def test_a_button_that_is_only_pressed_when_seen() -> None:
    body = """test('one', async ({ page }) => {
  if (await more.isVisible()) {
    await more.click();
  }
  await look(page, 'one');
});"""
    assert "skips a step" in _says(body)[0]
    # Another way for the other screens is no skipped step.
    assert _says(body.replace("  }\n  await look", "  } else {\n    await menu.click();\n  }\n  await look")) == []


def test_text_enlarged_before_the_page_is_opened() -> None:
    body = """async function cameras(page, zoom) {
  await enlargeText(page, zoom);
  await mockHome(page, 'admin');
  await page.goto('/cameras');
}
test('one', async ({ page }) => { await cameras(page, 1.3); await look(page, 'cameras'); });"""
    assert "before it opens the page" in _says(body)[0]
    right = """async function cameras(page, zoom) {
  await page.goto('/cameras');
  await enlargeText(page, zoom);
}
async function weather(page) { await page.goto('/weather'); }"""
    assert _says(right) == []


def test_an_empty_selector_measures_nothing() -> None:
    assert "empty selector" in _says("await page.evaluate(findCutText, '');")[0]
