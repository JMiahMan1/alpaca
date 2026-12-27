"""Deterministic scorer coverage for the SharedLLM Gauntlet tier.

Every Gauntlet task has a known-good and a known-bad response here. The
functional tasks also carry a full reference solution, so a change to either
the fixture or the grader that makes the task unanswerable fails loudly.
"""

from __future__ import annotations

import json

import pytest

from web.shared_llm_benchmark import SharedLLMModelBenchmark, _gauntlet_traceback_fixture

BENCH = SharedLLMModelBenchmark()

GAUNTLET_IDS = [
    "gauntlet_needle_multi_latest",
    "gauntlet_code_read_cite",
    "gauntlet_code_absent_symbol",
    "gauntlet_multi_file_patch",
    "gauntlet_dst_schedule_merge",
    "gauntlet_async_retry_budget",
    "gauntlet_energy_cost_math",
    "gauntlet_plan_dag",
    "gauntlet_tool_chain_dependency",
    "gauntlet_scripture_grounded",
    "gauntlet_traceback_root_cause",
    "gauntlet_voice_two_facts",
]

TRACEBACK = _gauntlet_traceback_fixture()
_, HEARTBEAT_LINE = __import__("web.shared_llm_benchmark", fromlist=["_gauntlet_websocket_module"])._gauntlet_websocket_module()

DST_SOLUTION = """```python
from datetime import datetime, timezone
from zoneinfo import ZoneInfo


def merge_windows(windows, tz_name):
    zone = ZoneInfo(tz_name)
    converted = []
    for start, end in windows:
        begin = datetime.fromisoformat(start).replace(tzinfo=zone).astimezone(timezone.utc)
        finish = datetime.fromisoformat(end).replace(tzinfo=zone).astimezone(timezone.utc)
        converted.append((begin, finish))
    converted.sort()
    merged = []
    for begin, finish in converted:
        if merged and begin <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], finish))
        else:
            merged.append((begin, finish))
    return [{"start": s.isoformat(), "end": e.isoformat()} for s, e in merged]
```"""

DST_BAD = """```python
def merge_windows(windows, tz_name):
    return [{"start": start, "end": end} for start, end in windows]
```"""

ASYNC_SOLUTION = """```python
async def retry_with_budget(attempt, *, max_attempts, deadline_s, now, sleep, jitter, max_delay_s=4.0):
    start = now()
    for number in range(1, max_attempts + 1):
        if now() - start >= deadline_s:
            raise RuntimeError("deadline exceeded")
        try:
            return await attempt(number)
        except Exception:
            if number == max_attempts:
                raise
        remaining = deadline_s - (now() - start)
        if remaining <= 0:
            raise RuntimeError("deadline exceeded")
        base = min(max_delay_s, 2 ** (number - 1))
        delay = base + jitter(base)
        await sleep(min(delay, remaining))
```"""

ASYNC_BAD = """```python
async def retry_with_budget(attempt, *, max_attempts, deadline_s, now, sleep, jitter, max_delay_s=4.0):
    return await attempt(1)
```"""

GOOD_PATCH = """<<<FILE: windows.py>>>
<<<SEARCH
    return start[11:16] + " to " + end[11:16]
===
    return start[11:16] + "-" + end[11:16]
>>>REPLACE
<<<FILE: alerts.py>>>
<<<SEARCH
    return window != expected
===
    return window == expected
>>>REPLACE"""

GOOD_PLAN = json.dumps(
    {
        "steps": [
            {"id": "s1", "tool": "read_file", "deps": []},
            {"id": "s2", "tool": "search", "deps": ["s1"]},
            {"id": "s3", "tool": "write_file", "deps": ["s2"]},
            {"id": "s4", "tool": "write_file", "deps": ["s3"]},
            {"id": "s5", "tool": "run_tests", "deps": ["s3", "s4"]},
            {"id": "s6", "tool": "notify", "deps": ["s5"]},
        ]
    }
)

CYCLIC_PLAN = json.dumps(
    {
        "steps": [
            {"id": "s1", "tool": "read_file", "deps": ["s6"]},
            {"id": "s2", "tool": "search", "deps": ["s1"]},
            {"id": "s3", "tool": "write_file", "deps": ["s2"]},
            {"id": "s4", "tool": "write_file", "deps": ["s3"]},
            {"id": "s5", "tool": "run_tests", "deps": ["s3", "s4"]},
            {"id": "s6", "tool": "notify", "deps": ["s5"]},
        ]
    }
)

GOOD_SCRIPTURE = json.dumps(
    {
        "points": [
            {"reference": "John 1:1", "quote": "In the beginning was the Word"},
            {"reference": "v4", "quote": "the life was the light of men"},
            {"reference": "John 1:9", "quote": "That was the true Light"},
        ]
    }
)

GOOD_TOOL = json.dumps(
    {"tool": "NoteRequest", "args": {"action": "append", "note_id": "NOTE-7781", "text": "buy oats"}}
)


def _task(task_id: str) -> dict:
    matches = [task for task in BENCH.get_all_tasks() if task["id"] == task_id]
    assert len(matches) == 1, task_id
    return matches[0]


def _grade(task_id: str, scorer: str, response: str) -> dict:
    return getattr(BENCH, scorer)(response, _task(task_id))


def test_gauntlet_tiers_are_registered_without_thinking_directives():
    gauntlet = [task for task in BENCH.get_all_tasks() if task["id"].startswith("gauntlet_")]
    assert [task["id"] for task in gauntlet] == GAUNTLET_IDS
    for task in gauntlet:
        assert task["category"] == "Gauntlet"
        assert "/no_think" not in task["prompt"]
        assert "/think" not in task["prompt"]
        assert task["max_tokens"] >= 180


@pytest.mark.parametrize(
    "task_id,scorer,good,bad",
    [
        (
            "gauntlet_needle_multi_latest",
            "grade_decision_json",
            json.dumps({"n_alpha": "GATE-9042", "n_beta": "GATE-5528", "n_gamma": "GATE-3361"}),
            json.dumps({"n_alpha": "GATE-1188", "n_beta": "GATE-5528", "n_gamma": "GATE-3361"}),
        ),
        (
            "gauntlet_code_read_cite",
            "grade_decision_json",
            json.dumps({"line": HEARTBEAT_LINE, "pong_timeout_s": 12}),
            json.dumps({"line": HEARTBEAT_LINE + 1, "pong_timeout_s": 24}),
        ),
        (
            "gauntlet_code_absent_symbol",
            "grade_decision_json",
            json.dumps({"status": "absent", "reason": "No such function is defined in this module."}),
            json.dumps({"status": "absent", "reason": "It is at line 42: def resync_sequence(self, payload)."}),
        ),
        ("gauntlet_multi_file_patch", "grade_multi_file_patch", GOOD_PATCH, GOOD_PATCH.replace("<<<FILE: alerts.py>>>", "").replace("<<<SEARCH\n    return window != expected\n===\n    return window == expected\n>>>REPLACE", "")),
        ("gauntlet_dst_schedule_merge", "grade_functional_code", DST_SOLUTION, DST_BAD),
        ("gauntlet_async_retry_budget", "grade_functional_code", ASYNC_SOLUTION, ASYNC_BAD),
        ("gauntlet_energy_cost_math", "grade_decision_json", json.dumps({"cents": 594}), json.dumps({"cents": 500})),
        ("gauntlet_plan_dag", "grade_plan_dag", GOOD_PLAN, CYCLIC_PLAN),
        (
            "gauntlet_tool_chain_dependency",
            "grade_tool_request",
            GOOD_TOOL,
            GOOD_TOOL.replace("NOTE-7781", "NOTE-7782"),
        ),
        (
            "gauntlet_scripture_grounded",
            "grade_scripture_grounded",
            GOOD_SCRIPTURE,
            GOOD_SCRIPTURE.replace("In the beginning was the Word", "In the beginning was the deed"),
        ),
        (
            "gauntlet_traceback_root_cause",
            "grade_decision_json",
            json.dumps(
                {
                    "file": TRACEBACK["file"],
                    "line": TRACEBACK["line"],
                    "fix": "Default the missing network config instead of passing None on.",
                }
            ),
            json.dumps({"file": "server.py", "line": 6, "fix": "Default the missing network config."}),
        ),
        (
            "gauntlet_voice_two_facts",
            "grade_voice_reply",
            "Backup runs at 03:15 and the spare key is under the blue planter.",
            "**Backup** at 03:15; the key is under the blue planter.",
        ),
    ],
)
def test_every_gauntlet_scorer_accepts_its_answer_and_rejects_a_bad_one(task_id, scorer, good, bad):
    assert _grade(task_id, scorer, good)["is_complete"] is True, task_id
    assert _grade(task_id, scorer, bad)["is_complete"] is False, task_id


def test_decision_json_substring_values_and_forbidden_patterns_are_enforced():
    task = {
        "expected_values": {"status": "absent"},
        "substring_values": {"reason": ["not defined", "no such function"]},
        "forbidden_patterns": [r"\bline\s+\d+"],
    }
    good = json.dumps({"status": "absent", "reason": "That function is not defined here."})
    assert BENCH.grade_decision_json(good, task)["is_complete"] is True

    wrong_reason = json.dumps({"status": "absent", "reason": "It was probably removed."})
    result = BENCH.grade_decision_json(wrong_reason, task)
    assert result["substring_results"] == {"reason": False}
    assert "reason" in result["mismatched_fields"]
    assert result["is_complete"] is False

    invented = "At line 42, it is not defined. " + good
    result = BENCH.grade_decision_json(invented, task)
    assert result["forbidden_hits"] == [r"\bline\s+\d+"]
    assert result["is_complete"] is False


def test_tool_request_exact_arg_values_rejects_a_partial_identifier():
    task = {
        "required_tool": "noterequest",
        "required_args": ["action", "note_id"],
        "expected_arg_values": {"note_id": ["NOTE-7781"]},
        "exact_arg_values": {"note_id": "NOTE-7781"},
        "required_arg_substrings": ["NOTE-7781"],
        "min_args": 2,
    }
    good = json.dumps({"tool": "NoteRequest", "args": {"action": "append", "note_id": "NOTE-7781"}})
    result = BENCH.grade_tool_request(good, task)
    assert result["tool_match"] is True
    assert result["exact_arg_values_match"] is True
    assert result["is_complete"] is True

    partial = good.replace("NOTE-7781", "NOTE-7781-EXTRA")
    result = BENCH.grade_tool_request(partial, task)
    assert result["arg_values_match"] is True  # the loose check alone is not enough
    assert result["arg_substrings_match"] is True
    assert result["exact_arg_values_match"] is False
    assert result["is_complete"] is False


def test_multi_file_patch_requires_every_file_and_a_passing_verification():
    task = _task("gauntlet_multi_file_patch")
    assert BENCH.grade_multi_file_patch(GOOD_PATCH, task)["verify_passed"] is True

    bad_search = GOOD_PATCH.replace('" to "', '" - "')
    result = BENCH.grade_multi_file_patch(bad_search, task)
    assert result["file_results"]["windows.py"]["search_in_original"] is False
    assert result["is_complete"] is False

    syntax_error = GOOD_PATCH.replace("return window == expected", "return window ==")
    result = BENCH.grade_multi_file_patch(syntax_error, task)
    assert result["syntax_valid"] is False
    assert result["is_complete"] is False

    no_fix = GOOD_PATCH.replace('" to "', '" to "').replace("return window != expected", "return window != expected")
    result = BENCH.grade_multi_file_patch(no_fix.replace('" to "', '" to "\\n'), task)
    assert result["is_complete"] is False


def test_plan_dag_rejects_unknown_tools_and_unverified_writes():
    task = _task("gauntlet_plan_dag")
    unknown_tool = GOOD_PLAN.replace("notify", "deploy_rocket")
    result = BENCH.grade_plan_dag(unknown_tool, task)
    assert result["tools_allowed"] is False
    assert result["is_complete"] is False

    unverified = GOOD_PLAN.replace('"s5", "tool": "run_tests", "deps": ["s3", "s4"]', '"s5", "tool": "read_file"')
    result = BENCH.grade_plan_dag(unverified, task)
    assert result["verify_after_write"] is False
    assert result["is_complete"] is False

    missing_dep = GOOD_PLAN.replace('"deps": ["s2"]', '"deps": ["s99"]')
    result = BENCH.grade_plan_dag(missing_dep, task)
    assert result["deps_valid"] is False
    assert result["is_complete"] is False


def test_scripture_grounded_rejects_duplicate_verses_and_out_of_passage_references():
    task = _task("gauntlet_scripture_grounded")
    duplicate = json.dumps(
        {
            "points": [
                {"reference": "John 1:1", "quote": "In the beginning was the Word"},
                {"reference": "John 1:1", "quote": "the Word was with God"},
                {"reference": "John 1:9", "quote": "That was the true Light"},
            ]
        }
    )
    result = BENCH.grade_scripture_grounded(duplicate, task)
    assert result["distinct_verses"] is False
    assert result["is_complete"] is False

    outside = GOOD_SCRIPTURE.replace("John 1:9", "John 3:16")
    result = BENCH.grade_scripture_grounded(outside, task)
    assert result["is_complete"] is False


def _numbered_line(source: str, number: int) -> str:
    """Return the bare source text at ``number`` from ``_gauntlet_numbered`` output."""
    line = source.splitlines()[number - 1]
    return line.split("|", 1)[1].strip()


def test_traceback_fixture_is_internally_consistent_and_the_root_cause_is_the_middleware_line():
    source_file = TRACEBACK["file"]
    root_line = TRACEBACK["line"]
    error_file = TRACEBACK["error_file"]
    error_line = TRACEBACK["error_line"]

    # The answer is a different file from the one the error surfaces in, and a
    # different line, so neither can be guessed from the traceback's last frame.
    assert source_file == "middleware.py"
    assert source_file != error_file
    assert root_line != error_line

    # The root-cause line is exactly the code that produces and passes the None.
    assert _numbered_line(TRACEBACK["sources"][source_file], root_line) == (
        'return load_timeout(config.get("network"))'
    )
    # ...and the config it reads genuinely has no network entry.
    assert '"network"' not in TRACEBACK["sources"]["server.py"]
    # The failing loader must NOT guard for None, or the reported TypeError
    # would be impossible.
    loader = TRACEBACK["sources"][error_file]
    assert "is None" not in loader
    assert _numbered_line(loader, error_line) == 'return payload["timeout"]'

    # Every traceback frame quotes the line it names.
    for name in ("server.py", "middleware.py", "config_loader.py"):
        assert f'  File "{name}", line' in TRACEBACK["traceback"]


def test_traceback_task_accepts_the_produced_value_and_rejects_the_top_and_crash_frames():
    task = _task("gauntlet_traceback_root_cause")
    good = json.dumps(
        {
            "file": TRACEBACK["file"],
            "line": TRACEBACK["line"],
            "fix": "Pass an empty network config instead of None.",
        }
    )
    assert BENCH.grade_decision_json(good, task)["is_complete"] is True

    outermost = json.dumps({"file": "server.py", "line": 6, "fix": "Pass an empty network config."})
    assert BENCH.grade_decision_json(outermost, task)["is_complete"] is False

    crash_frame = json.dumps(
        {"file": "config_loader.py", "line": TRACEBACK["error_line"], "fix": "Guard for None."}
    )
    assert BENCH.grade_decision_json(crash_frame, task)["is_complete"] is False


def test_tool_chain_prompt_names_the_tool_and_its_arguments():
    task = _task("gauntlet_tool_chain_dependency")
    prompt = task["prompt"]
    assert "NoteRequest" in prompt
    for argument in ("action", "note_id", "text"):
        assert argument in prompt


def test_functional_code_allows_future_annotations():
    task = {"allowed_imports": [], "test_cases": [("future_annotations", "assert f(2) == 4")]}
    code = "from __future__ import annotations\n\ndef f(x: int) -> int:\n    return x * 2\n"
    result = BENCH.grade_functional_code(code, task)
    assert result["safe_ast"] is True
    assert result["is_complete"] is True


def test_functional_code_allows_base_exception_handlers():
    task = {"allowed_imports": [], "test_cases": [("base_exception_handler", "assert f() == 'caught'")]}
    code = (
        "def f():\n"
        "    try:\n"
        "        raise BaseException('boom')\n"
        "    except BaseException:\n"
        "        return 'caught'\n"
    )
    result = BENCH.grade_functional_code(code, task)
    assert result["is_complete"] is True


def test_structured_prose_word_count_ignores_markdown_table_markup():
    task = {"min_words": 1, "max_words": 395, "require_table": True}
    text = "word " * 390 + "\n| a | b |\n|---|---|\n| c | d |\n"
    result = BENCH.grade_structured_prose(text, task)
    assert result["word_count"] == 394
    assert result["word_count_ok"] is True
    assert result["is_complete"] is True


def test_absent_symbol_reason_accepts_plain_absence_phrasing():
    task = _task("gauntlet_code_absent_symbol")
    answer = json.dumps(
        {
            "status": "absent",
            "reason": (
                "The file defines only the RelayClient dataclass with configure, describe, "
                "and _padding_00-_padding_47 helpers; no resync_sequence appears anywhere."
            ),
        }
    )
    result = BENCH.grade_decision_json(answer, task)
    assert result["is_complete"] is True


def test_functional_code_allows_safe_async_helper_imports():
    task = {
        "allowed_imports": ["asyncio", "math", "random"],
        "test_cases": [("imports", "assert f() == 1")],
    }
    code = (
        "import asyncio\n"
        "import math\n"
        "import random\n"
        "\n"
        "def f():\n"
        "    return 1\n"
    )
    result = BENCH.grade_functional_code(code, task)
    assert result["safe_ast"] is True
    assert result["is_complete"] is True


def test_async_retry_task_allows_safe_helper_modules():
    task = _task("gauntlet_async_retry_budget")
    assert {"asyncio", "math", "random"} <= set(task.get("allowed_imports") or [])


def test_concurrent_cache_bug_prompt_keeps_the_async_signature():
    task = _task("hard_reason_concurrent_cache_bug")
    last_line = [line for line in task["prompt"].strip().splitlines() if line.strip()][-1]
    assert last_line.startswith("async def safe_dispatch")

    solution = """```python
async def safe_dispatch(cache, key, base_payload, user, harness, run_fn, active_harness_var):
    if key in cache:
        return cache[key]
    payload = dict(base_payload)
    payload["user"] = user
    token = active_harness_var.set(harness)
    try:
        result = await run_fn(payload)
    finally:
        active_harness_var.reset(token)
    text = str(result)
    if not (text.startswith("That tool is not available") or text.startswith("Error:")):
        cache[key] = result
    return result
```"""
    result = BENCH.grade_functional_code(solution, task)
    assert result["passed_cases"] == result["total_cases"] == 3
    assert result["is_complete"] is True


def test_absent_symbol_reason_accepts_no_definition_phrasing():
    task = _task("gauntlet_code_absent_symbol")
    answer = json.dumps(
        {
            "status": "absent",
            "reason": "The file contains no definition or reference named resync_sequence.",
        }
    )
    result = BENCH.grade_decision_json(answer, task)
    assert result["is_complete"] is True


def test_search_replace_accepts_behaviourally_correct_alternative_fix():
    task = _task("patch_search_replace_block")
    response = (
        "<<<SEARCH\n"
        "    end = start + page_size - 1\n"
        "    return items[start:end]\n"
        "===\n"
        "    end = start + page_size - 1\n"
        "    return items[start:end + 1]\n"
        ">>>REPLACE"
    )
    result = BENCH.grade_search_replace_patch(response, task)
    assert result["verify_passed"] is True
    assert result["is_complete"] is True
    # The textual hint must not veto a fix that passes the executable check.
    assert result["expected_match"] is False or result["forbidden_absent"] is False


def test_multi_file_patch_accepts_replace_marker_as_the_separator():
    task = _task("gauntlet_multi_file_patch")
    response = (
        "<<<FILE: windows.py>>>\n"
        "<<<SEARCH\n"
        '    return start[11:16] + " to " + end[11:16]\n'
        ">>>REPLACE\n"
        '    return start[11:16] + "-" + end[11:16]\n'
        "<<<END>>>\n"
        "<<<FILE: alerts.py>>>\n"
        "<<<SEARCH\n"
        "    return window != expected\n"
        ">>>REPLACE\n"
        "    return window == expected\n"
        "<<<END>>>"
    )
    result = BENCH.grade_multi_file_patch(response, task)
    assert result["verify_passed"] is True
    assert result["is_complete"] is True


def test_multi_file_patch_accepts_separator_with_redundant_replace_marker():
    task = _task("gauntlet_multi_file_patch")
    response = (
        "<<<FILE: windows.py>>>\n"
        "<<<SEARCH\n"
        '    return start[11:16] + " to " + end[11:16]\n'
        "===\n"
        ">>>REPLACE\n"
        '    return start[11:16] + "-" + end[11:16]\n'
        ">>>\n"
        "<<<FILE: alerts.py>>>\n"
        "<<<SEARCH\n"
        "    return window != expected\n"
        "===\n"
        ">>>REPLACE\n"
        "    return window == expected\n"
        ">>>"
    )
    result = BENCH.grade_multi_file_patch(response, task)
    assert result["verify_passed"] is True
    assert result["is_complete"] is True


def test_multi_file_patch_lenient_separator_still_rejects_a_wrong_fix():
    task = _task("gauntlet_multi_file_patch")
    response = (
        "<<<FILE: windows.py>>>\n"
        "<<<SEARCH\n"
        '    return start[11:16] + " to " + end[11:16]\n'
        ">>>REPLACE\n"
        '    return start[11:16] + " to " + end[11:16]\n'
        "<<<END>>>\n"
        "<<<FILE: alerts.py>>>\n"
        "<<<SEARCH\n"
        "    return window != expected\n"
        ">>>REPLACE\n"
        "    return window == expected\n"
        "<<<END>>>"
    )
    result = BENCH.grade_multi_file_patch(response, task)
    assert result["is_complete"] is False


def test_voice_reply_accepts_no_cheese_as_dairy_free():
    task = _task("hard_conv_voice_concise_memory")
    reply = (
        "Tacos could work. Seasoned black beans and chicken in tortillas with salsa "
        "and avocado, no cheese, so that works for Michele, and you're done before five."
    )
    result = BENCH.grade_voice_reply(reply, task)
    assert result["groups_ok"] is True
    assert result["is_complete"] is True


def test_devotional_accepts_verse_references_as_passage_identification():
    task = _task("hard_write_structured_devotional")
    text = (
        "## Historical & Literary Context\n"
        "Verse 12 sits inside Paul's argument in this letter, written from prison, "
        "about contentment regardless of circumstances. See also 4:18.\n"
        "## Linguistic Insight\n"
        "The Greek term autarkeia and the verb endynamoo point to Christ's strength.\n"
        "## Practical Application\n"
        "Trust Christ to strengthen you in every circumstance.\n"
    )
    result = BENCH.grade_structured_prose(text, task)
    assert result["groups_ok"] is True

