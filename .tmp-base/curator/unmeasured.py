"""Finds a layout test that opens pages or tabs but never measures them.

In December 2026 five of nine jobs about unreadable labels came with such a test: it clicked through
every tab and then measured only the last one, it went through a list of tabs and used the name only for
the picture, or it skipped a tab without a word when the button had another name. The tests passed, the reviewer saw every tab named, and the faults stayed on the pages.

Only specs that measure at all (``findCutText``, ``findCollisions``) are looked at. A tab or page that is
opened must be measured before the next one, and a step may not be skipped when its button is missing.
"""

from __future__ import annotations

import re

SPEC = re.compile(r"\.spec\.[tj]sx?$")
MEASURES = ("findCutText", "findCollisions")
#: Opened one after the other without a look at any of them.
MIN_UNSEEN = 3
_FUNCTION = re.compile(r"(?:async\s+)?function\s+(\w+)\s*\(|const\s+(\w+)\s*=\s*async\s*\(")
_BOUNDARY = re.compile(r"(?:^|\s)(?:async\s+)?function\s+\w+\s*\(|const\s+\w+\s*=\s*async\s*\(|\btest(?:\.\w+)*\s*\(")
_OPENS = re.compile(
    r"\.goto\(|getByRole\(\s*['\"]tab['\"][^;]{0,160}?\.click\(|getByTestId\(\s*[`'\"][^`'\"]*\btab[^;]{0,160}?\.click\("
)
_LOOP = re.compile(r"\bfor\s*\(\s*const\s+[^;{}]*?\s+of\s+(\[[^;]*?\]|[\w.]+)(?:\s+as\s+const)?\s*\)\s*\{")
_SKIPS = re.compile(r"\bif\s*\(\s*await\s+[^;{}]*?\.count\(\)[^;{}]*?\)\s*\{?\s*await\s+[^;]*?\.click\(")


#: Enlarged text is a style on the open page: the next page starts without it.
_ENLARGED_TOO_EARLY = re.compile(
    r"\benlargeText\([^;]*;(?:\s*(?:await\s+)?(?:mock\w*|quietHotReload|page\.(?:route|on|setViewportSize|addInitScript))"
    r"\([^;]*;)*\s*(?:await\s+)?page\.goto\("
)
_EMPTY = re.compile(r"\bevaluate\(\s*(?:findCutText|findCollisions)\s*,\s*(?:''|\"\")\s*\)")
_WHEN_SEEN = re.compile(r"\bif\s*\(\s*await\s+[\w.]+\.isVisible\([^)]*\)\s*\)\s*\{")


def _body(text: str, start: int) -> int:
    """The end of the block whose opening brace is at or after ``start``."""
    depth = 0
    for at in range(text.index("{", start), len(text)):
        depth += {"{": 1, "}": -1}.get(text[at], 0)
        if depth == 0:
            return at + 1
    return len(text)


def _without_comments(text: str) -> str:
    return re.sub(r"/\*.*?\*/|(?<!:)//[^\n]*", "", text, flags=re.DOTALL)


def _measurers(text: str) -> set[str]:
    """The two checks and every helper of this file that ends up calling one of them."""
    bodies = {}
    for found in _FUNCTION.finditer(text):
        arrow = text.find("{", text.find(")", found.end()))
        if arrow > 0:
            bodies[found[1] or found[2]] = text[arrow:_body(text, arrow)]
    names = set(MEASURES)
    while True:
        more = {n for n, body in bodies.items() if n not in names and any(re.search(rf"\b{m}\b", body) for m in names)}
        if not more:
            return names
        names |= more


def _many(items: str) -> bool:
    """A list written out with fewer than three entries is short; any other list may be long."""
    if not items.startswith("["):
        return True
    return len(re.findall(r"\[[^\[\]]*\]", items[1:-1]) or [i for i in items[1:-1].split(",") if i.strip()]) >= MIN_UNSEEN


def _unseen(text: str, looks: re.Pattern[str]) -> bool:
    for loop in _LOOP.finditer(text):
        body = text[loop.end() - 1 : _body(text, loop.end() - 1)]
        if _many(loop[1]) and _OPENS.search(body) and not looks.search(body) and not _BOUNDARY.search(body):
            return True
    marks = [(m.start(), "open") for m in _OPENS.finditer(text)]
    marks += [(m.start(), "look") for m in looks.finditer(text)] + [(m.start(), "new") for m in _BOUNDARY.finditer(text)]
    opened = 0
    for _, kind in sorted(marks):
        opened = opened + 1 if kind == "open" else 0
        if opened >= MIN_UNSEEN:
            return True
    return False


def _arguments(text: str, opening: int) -> list[str]:
    """The arguments of the call whose bracket opens at ``opening``."""
    parts, depth, start = [], 0, opening + 1
    for at in range(opening, len(text)):
        depth += {"(": 1, "[": 1, "{": 1, ")": -1, "]": -1, "}": -1}.get(text[at], 0)
        if depth == 0 or (depth == 1 and text[at] == ","):
            parts.append(text[start:at])
            start = at + 1
        if depth == 0:
            break
    return parts


def _only_named(text: str, looks: re.Pattern[str]) -> str:
    """The loop variable that stands in the picture's name and opens nothing; empty when there is none."""
    takes = {m[1]: len(_arguments(text, m.end() - 1)) for m in re.finditer(r"\bfunction\s+(\w+)\s*\(", text)}
    for loop in re.finditer(r"\bfor\s*\(\s*const\s+(\w+)\s+of\s+(\[[^;]*?\]|\w+)(?:\s+as\s+const)?\s*\)\s*\{", text):
        name, body = loop[1], text[loop.end() - 1 : _body(text, loop.end() - 1)]
        if not _many(loop[2]) or not looks.search(body) or not re.search(rf"\b{name}\b", body):
            continue
        # Names of pictures and findings only; `tab-${tab}` in a click or an address does open something.
        used = "\n".join(
            re.sub(r"`[^`]*`", "``", line) if looks.search(line) or re.search(r"\b(?:shot|screenshot)\(", line) else line
            for line in body.split("\n")
        )
        for call in re.finditer(r"\b(\w+)\s*\(", used):
            # An argument the helper does not take changes nothing.
            extra = _arguments(used, call.end() - 1)[takes.get(call[1], 99) :]
            for argument in extra:
                used = used.replace(argument, re.sub(rf"\b{name}\b", "", argument), 1) if argument.strip() == name else used
        if not re.search(rf"\b{name}\b", used):
            return name
    return ""


def _skips(text: str) -> int:
    """Clicks that are left out without a word when the button is not there."""
    found = len(_SKIPS.findall(text))
    for when in _WHEN_SEEN.finditer(text):
        end = _body(text, when.end() - 1)
        body = text[when.end() - 1 : end]
        # With another way for the other screens (else, or return and then that way) nothing is skipped.
        if ".click(" in body and not re.search(r"\breturn\b", body) and not text[end:].lstrip().startswith("else"):
            found += 1
    return found


def unmeasured_steps(files: dict[str, tuple[str | None, str | None]]) -> list[str]:
    """What to tell the worker about each changed layout test that looks away; empty when all is well."""
    found = []
    for path, (old, new) in sorted(files.items()):
        if not SPEC.search(path) or not new or not any(m in new for m in MEASURES):
            continue
        text, before = _without_comments(new), _without_comments(old or "")
        looks = re.compile(r"\b(?:" + "|".join(sorted(_measurers(text))) + r")\b\s*[(,]")
        earlier = re.compile(r"\b(?:" + "|".join(sorted(_measurers(before))) + r")\b\s*[(,]")
        if _unseen(text, looks) and not (old and _unseen(before, earlier)):
            found.append(
                f"{path} opens several tabs or pages one after the other and measures only the last one: measure each"
                " one after its own content is visible, before the next is opened"
            )
        named = _only_named(text, looks)
        if named and not (old and _only_named(before, earlier)):
            found.append(
                f"{path} goes through a list as `{named}` but uses it only for the name of the picture, so it measures the"
                " same screen every time: open each one and expect its own content first"
            )
        if _ENLARGED_TOO_EARLY.search(text) and not _ENLARGED_TOO_EARLY.search(before):
            found.append(
                f"{path} enlarges the text before it opens the page, which throws the sizes away: open the page, wait for"
                " its content, then enlargeText, then measure"
            )
        if _EMPTY.search(text) and not _EMPTY.search(before):
            found.append(f"{path} measures an empty selector, which finds nothing: give it 'main' or 'body'")
        if _skips(text) > _skips(before):
            found.append(
                f"{path} skips a step without a word when its button is not there (if count() or isVisible(), then click):"
                " expect the button to be visible, so that a wrong name fails the test"
            )
    return found
