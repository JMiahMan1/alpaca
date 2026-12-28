"""Finds work that a job threw away instead of repairing it.

In December 2026 a job that only had to enlarge some labels replaced a 403-line page by 44 lines
to get past one error. Every check passed, because the tests of the lost parts were never asked for.
A file that loses most of its lines goes back to the worker, unless the lines now stand in another
file or the brief itself asks for it.

The same week a job stripped the ``sm:`` prefix from 86 classes while enlarging labels, which forced
the wide desktop columns on every phone. ``lost_breakpoints`` sends that back too.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

CODE = {".py", ".ts", ".tsx", ".js", ".jsx", ".java", ".kt", ".html", ".sh", ".css", ".go", ".rs", ".vue", ".swift"}
MIN_LOST = 60
MAX_SHARE_LOST = 0.4
BREAKPOINT_CODE = {".tsx", ".jsx", ".html", ".vue"}
MIN_BREAKPOINTS_LOST = 12
_BREAKPOINT = re.compile(r"(?<![\w-])(?:sm|md|lg|xl|2xl):(?!text-(?:xs|sm|base|lg|xl)\b)([\w\[\]().,%/-]+)")
_NOT = re.compile(r"\b(?:never|not|don't|without|nothing)\b", re.IGNORECASE)
_FEATURE_REMOVAL = re.compile(
    r"\b(?:remove|delete|drop|retire|strip)\s+(?:all\s+|every\s+|remaining\s+)+[`'\"]?([a-z][a-z0-9_-]{2,})\b",
    re.IGNORECASE,
)
_GENERIC_SUBJECTS = frozenset({
    "all", "the", "file", "files", "page", "pages", "code", "test", "tests",
    "line", "lines", "text", "item", "items", "part", "parts", "check", "checks",
    "cut", "old", "unused", "extra", "some", "any", "this", "that", "every",
    "remaining", "existing", "references", "integrations",
})


def _stem_tokens(stem: str) -> set[str]:
    """Split a filename stem across snake_case, kebab-case, and CamelCase boundaries."""
    parts = re.findall(r"[A-Z]+(?=[A-Z][a-z]|\b)|[A-Z]?[a-z]+|[0-9]+", stem)
    return {p.lower() for p in parts if len(p) >= 3}


def _lines(text: str | None) -> list[str]:
    return [line.strip() for line in (text or "").splitlines() if line.strip()]


def _brief_asks_for_it(path: str, brief: str) -> bool:
    """``Split AdminPeople.tsx`` or ``remove all Cline`` asks for it; ``remove the cut text in AdminPeople.tsx`` does not."""
    stem = Path(path).stem
    asked = re.compile(
        r"\b(?:remove|delete|split|move|retire|shorten|slim)\s+(?:up\s+|down\s+)?(?:the\s+)?(?:file\s+|page\s+)?[`'\"]?(?:[\w./-]*/)?"
        + re.escape(stem) + r"\b",
        re.IGNORECASE,
    )
    tokens = _stem_tokens(stem)
    for line in brief.splitlines():
        asked_match = asked.search(line)
        if asked_match and not _NOT.search(line[: asked_match.start()]):
            return True
        for match in _FEATURE_REMOVAL.finditer(line):
            if _NOT.search(line[: match.start()]):
                continue
            subject = match.group(1).lower()
            if subject not in _GENERIC_SUBJECTS and subject in tokens:
                return True
    return False


def lost_code(files: dict[str, tuple[str | None, str | None]], brief: str = "") -> list[str]:
    """What to tell the worker about each file that lost most of its code; empty when nothing did."""
    arrived: Counter[str] = Counter()
    for old, new in files.values():
        arrived.update(Counter(_lines(new)) - Counter(_lines(old)))
    found = []
    for path, (old, new) in sorted(files.items()):
        before, after = _lines(old), _lines(new)
        lost = len(before) - len(after)
        if Path(path).suffix not in CODE or lost < MIN_LOST or lost < len(before) * MAX_SHARE_LOST:
            continue
        gone = Counter(before) - Counter(after)
        moved = sum((gone & arrived).values())
        if lost - moved < MIN_LOST or _brief_asks_for_it(path, brief):
            continue
        found.append(
            f"{path} went from {len(before)} to {len(after)} lines and the brief does not ask for that: bring back"
            f" what is missing (git show the version before this job) and repair the fault instead of removing the code"
        )
    return found


def lost_breakpoints(files: dict[str, tuple[str | None, str | None]]) -> list[str]:
    """Pages whose ``sm:``/``md:`` rules now apply at every width: the class stayed, its prefix went."""
    found = []
    total = 0
    for path, (old, new) in sorted(files.items()):
        if old is None or new is None or Path(path).suffix not in BREAKPOINT_CODE:
            continue
        gone = Counter(_BREAKPOINT.findall(old)) - Counter(_BREAKPOINT.findall(new))
        plain = {name: _plain(name, new) - _plain(name, old) for name in gone}
        stripped = sum(min(count, max(plain[name], 0)) for name, count in gone.items())
        if stripped:
            total += stripped
            found.append(f"{path} ({stripped})")
    if total < MIN_BREAKPOINTS_LOST:
        return []
    return [
        "the sm:/md:/lg: prefix was taken off layout classes, so phones now get the desktop layout: put the prefixes"
        " back in " + ", ".join(found)
    ]


def _plain(name: str, text: str) -> int:
    return len(re.findall(r"(?<![\w:-])" + re.escape(name) + r"(?![\w-])", text))
