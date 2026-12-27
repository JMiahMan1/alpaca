"""A job may not throw code away to get past an error."""

from __future__ import annotations

from curator.lost_code import lost_breakpoints, lost_code

PAGE = "\n".join(f"const part{n} = show({n});" for n in range(400))
STUB = "\n".join(PAGE.splitlines()[:40])
PATH = "src/admin/AdminPeople.tsx"


def test_a_page_cut_down_to_a_stub_goes_back():
    [reason] = lost_code({PATH: (PAGE, STUB)}, "Make the labels in AdminPeople.tsx larger. Never remove anything.")
    assert PATH in reason and "400 to 40" in reason


def test_a_deleted_file_goes_back():
    assert lost_code({PATH: (PAGE, None)}, "Make the labels larger.")


def test_code_that_moved_to_another_file_is_fine():
    rest = "\n".join(PAGE.splitlines()[40:])
    assert lost_code({PATH: (PAGE, STUB), "src/admin/parts.tsx": (None, rest)}) == []


def test_the_brief_can_ask_for_it():
    assert lost_code({PATH: (PAGE, STUB)}, "1. Split AdminPeople.tsx into smaller parts.") == []
    assert lost_code({PATH: (PAGE, STUB)}, "1. Remove the cut text in AdminPeople.tsx.")
    assert lost_code({PATH: (PAGE, STUB)}, "1. Do not delete anything from AdminPeople.tsx.")


def test_explicit_feature_removal_allows_deleting_matching_files_only():
    brief = "# Alpaca: remove ALL Cline API integrations and references"
    assert lost_code({"curator/cline_client.py": (PAGE, None)}, brief) == []
    assert lost_code({"tests/test_curator_cline_client.py": (PAGE, "")}, brief) == []
    assert lost_code({"src/ClineAdapter.tsx": (PAGE, None)}, brief) == []
    # Unrelated files are still protected against being gutted.
    assert lost_code({"curator/supervisor.py": (PAGE, STUB)}, brief)
    # Negated instructions do not allow deletion.
    assert lost_code({"curator/cline_client.py": (PAGE, None)}, "Never remove all Cline files.")


def test_changed_lines_small_files_and_data_are_left_alone():
    assert lost_code({PATH: (PAGE, PAGE.replace("show", "draw"))}) == []
    assert lost_code({"src/a.ts": (STUB, "")}) == []
    assert lost_code({"package-lock.json": (PAGE, STUB)}) == []


ROWS = "\n".join(f'<div id="r{n}" className="flex flex-col sm:flex-row sm:items-end text-[10px]" />' for n in range(6))


def test_layout_rules_for_wide_screens_may_not_reach_phones():
    [reason] = lost_breakpoints({PATH: (ROWS, ROWS.replace("sm:", "").replace("text-[10px]", "text-xs"))})
    assert f"{PATH} (12)" in reason


def test_a_redesigned_row_or_a_dropped_small_size_is_fine():
    sizes = ROWS.replace("text-[10px]", "text-xs sm:text-[10px]")
    assert lost_breakpoints({PATH: (sizes, sizes.replace(" sm:text-[10px]", ""))}) == []
    assert lost_breakpoints({PATH: (ROWS, ROWS.replace("flex-col sm:flex-row sm:items-end", "flex-wrap"))}) == []
    assert lost_breakpoints({"src/a.py": (ROWS, ROWS.replace("sm:", ""))}) == []
