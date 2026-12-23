"""Utility functions for parsing curator briefs."""

import re
from typing import List, Tuple


def count_numbered_points(brief_path: str) -> int:
    """Count top-level numbered points in a brief file.

    A top-level numbered point is a line starting with a number followed by
    a period and space, e.g. '1. ', '2. ', etc. Only lines at the top level
    are counted (not nested list items).

    Returns the number of points found. Returns 0 when no points are found
    (brief without numbers works as today).
    """
    try:
        with open(brief_path, encoding="utf-8") as f:
            lines = f.readlines()
    except OSError:
        return 0

    count = 0
    for line in lines:
        stripped = line.lstrip()
        # Match top-level numbered points: "1. ", "2. ", etc.
        # Must NOT have leading whitespace (nested items have leading whitespace)
        m = re.match(r"^(\d+)\.\s", line)
        if m:
            # Only count if there's no indent before the number
            # (lines starting with space or tab before the number are nested)
            if not line.startswith("  ") and not line.startswith("\t"):
                count += 1
    return count


def extract_numbered_points(brief_path: str) -> List[str]:
    """Extract the text of top-level numbered points from a brief file.

    Returns a list of point texts, with the number prefix stripped.
    """
    try:
        with open(brief_path, encoding="utf-8") as f:
            lines = f.readlines()
    except OSError:
        return []

    points = []
    for line in lines:
        m = re.match(r"^(\d+)\.\s(.*)", line)
        if m:
            # Only count top-level (no indent before the number)
            if not line.startswith("  ") and not line.startswith("\t"):
                points.append(m.group(2).strip())
    return points


def format_step_points(points: List[str], start_idx: int, end_idx: int) -> str:
    """Format a subset of points for display to the worker.

    Returns a string showing the points in the current step and a note
    about remaining points.
    """
    current_points = points[start_idx:end_idx]
    remaining = points[end_idx:] if end_idx < len(points) else []

    lines = [f"Points {start_idx + 1} to {min(end_idx, len(points))} of {len(points)}:"]
    for i, point in enumerate(current_points, start=start_idx + 1):
        lines.append(f"  {i}. {point}")

    if remaining:
        lines.append(f"\n{len(remaining)} more points come next step.")

    return "\n".join(lines)


def determine_step_info(brief_path: str, step_size: int = 3) -> Tuple[int, int, str]:
    """Determine the step range and info string for a brief.

    Returns (step_number, end_point_idx, info_string) where:
    - step_number: the current step (1-based)
    - end_point_idx: the index of the last point to show in this step
    - info_string: formatted text to show the worker
    """
    points = extract_numbered_points(brief_path)
    num_points = len(points)

    if num_points == 0:
        # No numbered points: return step 1 with end_idx = step_size (or total if less)
        step_number = 1
        end_point_idx = min(step_size, 0)  # no points, but we'll handle this
        info_string = "This brief has no numbered points. Please read the full brief for details."
        return step_number, end_point_idx, info_string

    # Calculate step boundaries
    step_number = (num_points - 1) // step_size + 1  # which step we're in
    # But for a new job, we always start at step 1
    # The step_size determines how many points per step

    # For the first step: points 1 to min(step_size, num_points)
    end_point_idx = min(step_size, num_points)

    # Format info string
    current_points = points[:end_point_idx]
    remaining = points[end_point_idx:]

    lines = [f"Points 1 to {end_point_idx} of {num_points}:"]
    for i, point in enumerate(current_points, start=1):
        lines.append(f"  {i}. {point}")

    if remaining:
        lines.append(f"\n{len(remaining)} more points come next step.")

    info_string = "\n".join(lines)

    return 1, end_point_idx, info_string