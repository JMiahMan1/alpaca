"""Utility functions for parsing curator briefs."""

import re

from .self_recovery import CONTINUE_MARK

# Points per step when neither the settings store key `curator.step_size` nor
# CURATOR_STEP_SIZE says otherwise.
DEFAULT_STEP_SIZE = 3
STEP_SIZE_SETTING_KEY = "curator.step_size"
STEP_SIZE_ENV = "CURATOR_STEP_SIZE"


def _is_cutoff_line(line: str) -> bool:
    """True when this line marks the start of the original/continued brief section.

    Points below this line belong to the original brief or the continue block,
    not to the new fixup/sent-back points that should be actioned now.
    """
    stripped = line.lstrip()
    if stripped.startswith("## Original brief") or stripped.startswith("# Original brief"):
        return True
    return bool(stripped.startswith(CONTINUE_MARK))


_EXTRA_INSTRUCTIONS_HEADER = "Extra instructions from the person who sent it back:"
_EXTRA_INSTRUCTIONS_STOPS = (
    "Commits so far",
    "Changed but not committed",
    "Go on from here",
    "## ",
    "# ",
)


def _extract_continue_instruction_points(lines: list[str]) -> list[str]:
    """Extract top-level numbered points from human override instructions below CONTINUE_MARK."""
    after_mark = False
    in_instructions = False
    points: list[str] = []
    for line in lines:
        stripped = line.lstrip()
        if not after_mark:
            if stripped.startswith(CONTINUE_MARK):
                after_mark = True
            continue
        if not in_instructions:
            if stripped.startswith(_EXTRA_INSTRUCTIONS_HEADER):
                in_instructions = True
            continue
        if any(stripped.startswith(stop) for stop in _EXTRA_INSTRUCTIONS_STOPS):
            break
        m = re.match(r"^(\d+)\.\s(.*)", line)
        if m and not line.startswith("  ") and not line.startswith("\t"):
            points.append(m.group(2).strip())
    return points


def _iter_numbered_points(brief_path: str) -> list[str]:
    """Return top-level numbered point texts for the active checklist.

    When a continued brief includes explicit numbered human instructions under
    ``CONTINUE_MARK`` (``Extra instructions from the person who sent it back:``),
    those numbered points supersede any older numbered points above the marker.
    Otherwise, return top-level numbered points above any original/continue marker.
    """
    try:
        with open(brief_path, encoding="utf-8") as f:
            lines = f.readlines()
    except OSError:
        return []

    override_points = _extract_continue_instruction_points(lines)
    if override_points:
        return override_points

    points: list[str] = []
    for line in lines:
        if _is_cutoff_line(line):
            break
        m = re.match(r"^(\d+)\.\s(.*)", line)
        if m and not line.startswith("  ") and not line.startswith("\t"):
            points.append(m.group(2).strip())
    return points


def count_numbered_points(brief_path: str) -> int:
    """Count top-level numbered points in a brief file.

    A top-level numbered point is a line starting with a number followed by
    a period and space, e.g. '1. ', '2. ', etc. Only lines at the top level
    are counted (not nested list items).

    Only points above the first "## Original brief" / "# Original brief"
    heading or the continue mark are counted, so a fixup or sent-back brief
    does not count the original brief's old numbers.

    Returns the number of points found. Returns 0 when no points are found
    (brief without numbers works as today).
    """
    return len(_iter_numbered_points(brief_path))


def extract_numbered_points(brief_path: str) -> list[str]:
    """Extract the text of top-level numbered points from a brief file.

    Only points above the first "## Original brief" / "# Original brief"
    heading or the continue mark are returned.

    Returns a list of point texts, with the number prefix stripped.
    """
    return _iter_numbered_points(brief_path)


def format_step_points(
    points: list[str],
    *,
    step: int,
    total_steps: int,
    step_start: int,
    step_end: int,
) -> str:
    """Format the current step's points as the worker instruction.

    This is the single formatter used by the supervisor so tests and the real
    prompt stay in sync.
    """
    num_points = len(points)
    current_points = points[step_start - 1 : step_end]
    remaining = points[step_end:]
    lines = [f"Do points {step_start} to {step_end} of {num_points} now, only these; the rest comes next."]
    for index, point in enumerate(current_points, start=step_start):
        lines.append(f"  {index}. {point}")
    if remaining:
        lines.append(f"{len(remaining)} more points come next step.")
    else:
        lines.append("This is the last step.")
    return f" **Step {step} of {total_steps}:** " + " ".join(lines)
