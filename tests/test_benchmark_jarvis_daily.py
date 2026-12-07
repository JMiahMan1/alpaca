"""Deterministic scorer coverage for the SharedLLM "Jarvis Daily" tier.

Every daily task carries a known-good and a known-bad response here, so a
grader that stops accepting a correct answer (or starts accepting a wrong one)
fails loudly. The functional tasks ship a full reference solution for the same
reason: a fixture and a grader that disagree make the task unanswerable.

The tier is deliberately deterministic: no LLM judge, synthetic data only, and
no thinking directives (thinking follows the model's profile).
"""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from web.app import active_run, active_run_lock, app
from web.shared_llm_benchmark import SharedLLMModelBenchmark

BENCH = SharedLLMModelBenchmark()

DAILY_IDS = [
    "daily_games_trivia_write",
    "daily_games_bible_trivia",
    "daily_games_answer_judge",
    "daily_games_logic_checkers",
    "daily_games_room_reducer",
    "daily_games_html_fix",
    "daily_games_space_invaders",
    "daily_games_host_line",
    "daily_sermon_outline",
    "daily_write_calendar",
    "daily_write_timer",
    "daily_write_note",
    "daily_voice_ttft",
    "daily_chat_memory_recall",
    "daily_chat_memory_correction",
    "daily_guardian_ocr",
]


def _task(task_id: str) -> dict:
    matches = [task for task in BENCH.get_all_tasks() if task["id"] == task_id]
    assert len(matches) == 1, task_id
    return matches[0]


def _grade(task_id: str, scorer: str, response: str) -> dict:
    return getattr(BENCH, scorer)(response, _task(task_id))


# --------------------------------------------------------------------------
# Fixtures: a good answer and a bad answer for every task
# --------------------------------------------------------------------------

GOOD_TRIVIA = json.dumps(
    [
        {
            "question": "How long can a giraffe's neck grow?",
            "answers": ["over six feet", "six feet"],
            "hint": "Think about how high it can reach.",
            "difficulty": 1,
        },
        {
            "question": "What food never spoils when it is sealed?",
            "answers": ["honey"],
            "hint": "A sweet golden spread.",
            "difficulty": 1,
        },
        {
            "question": "How many hearts does an octopus have?",
            "answers": ["three"],
            "hint": "More than a person has.",
            "difficulty": 2,
        },
        {
            "question": "How many centimeters taller can the Eiffel Tower stand in summer?",
            "answers": ["15", "fifteen"],
            "hint": "A small gain from the heat.",
            "difficulty": 2,
        },
        {
            "question": "Which of these is a berry: a strawberry or a banana?",
            "answers": ["banana"],
            "hint": "Not the red one.",
            "difficulty": 3,
        },
    ]
)
# The honey hint spells out its own answer, which the prompt forbids.
BAD_TRIVIA = GOOD_TRIVIA.replace("A sweet golden spread.", "The answer is honey.")

GOOD_BIBLE = json.dumps(
    [
        {"question": "Who was in the beginning?", "answers": ["the Word"], "reference": "John 1:1"},
        {"question": "What was the life?", "answers": ["the light of men"], "reference": "John 1:4"},
        {
            "question": "What did the darkness not comprehend?",
            "answers": ["the light"],
            "reference": "John 1:5",
        },
    ]
)
# John 1:20 is not part of the supplied passage.
BAD_BIBLE = GOOD_BIBLE.replace("John 1:5", "John 1:20")

GOOD_JUDGE = json.dumps({"verdicts": [True, True, True, True, False, False, False, False]})
BAD_JUDGE = json.dumps({"verdicts": [True] * 8})

CHECKERS_SOLUTION = """```python
def legal_moves(pieces):
    captures = []
    quiet = []
    for pos, code in pieces.items():
        row, col = (int(part) for part in pos.split(","))
        colour = code.lower()
        if colour != "r":
            continue
        if code.isupper():
            directions = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
        elif colour == "r":
            directions = [(-1, -1), (-1, 1)]
        else:
            directions = [(1, -1), (1, 1)]
        for dr, dc in directions:
            r1, c1 = row + dr, col + dc
            if not (0 <= r1 < 8 and 0 <= c1 < 8):
                continue
            occupant = pieces.get(str(r1) + "," + str(c1))
            if occupant is None:
                quiet.append(((row, col), (r1, c1)))
            elif occupant.lower() != colour:
                r2, c2 = r1 + dr, c1 + dc
                if 0 <= r2 < 8 and 0 <= c2 < 8 and (str(r2) + "," + str(c2)) not in pieces:
                    captures.append(((row, col), (r2, c2)))
    if captures:
        return sorted(captures)
    return sorted(quiet)
```"""

CHECKERS_BAD = """```python
def legal_moves(pieces):
    return []
```"""

REDUCER_SOLUTION = """```python
def reduce(state, event):
    new = {}
    for key, value in state.items():
        if isinstance(value, dict):
            new[key] = dict(value)
        elif isinstance(value, list):
            new[key] = list(value)
        else:
            new[key] = value
    new.setdefault("players", {})
    new.setdefault("answers", {})
    new.setdefault("scores", {})
    new.setdefault("accepted", [])
    new.setdefault("previous_accepted", [])
    new.setdefault("round_complete", None)
    if new.get("late_window_s") is None:
        new["late_window_s"] = 20

    def norm(value):
        return "".join(ch for ch in str(value).lower() if ch not in " .,!?")

    kind = event.get("type")
    if kind == "join":
        new["players"].setdefault(event["player_id"], {"player_id": event["player_id"]})
    elif kind == "answer":
        player = event["player_id"]
        text = event.get("answer", "")
        if player in new["answers"]:
            return new
        accepted = {norm(item) for item in new["accepted"]}
        previous = {norm(item) for item in new["previous_accepted"]}
        at = event.get("at")
        started = new.get("question_started_at")
        if at is not None and started is not None:
            if norm(text) in previous and norm(text) not in accepted:
                if at - started < new["late_window_s"]:
                    return new
        new["answers"][player] = text
    elif kind == "score":
        player = event["player_id"]
        new["scores"][player] = new["scores"].get(player, 0) + int(event.get("points", 0))
    elif kind == "next_round":
        new["round"] = int(new.get("round", 0)) + 1
        new["answers"] = {}
        new["round_complete"] = None
        new["question_started_at"] = event.get("at")
    elif kind == "timeout":
        new["round_complete"] = "timeout"
    return new
```"""

REDUCER_BAD = """```python
def reduce(state, event):
    return dict(state)
```"""

GOOD_HTML_PATCH = """<<<SEARCH
function restart() { render(); }
===
function restart() { score = 0; render(); }
>>>REPLACE"""

# Reloading the page "fixes" the score by discarding the game, which the bug
# report forbids, and it never resets the score variable itself.
BAD_HTML_PATCH = """<<<SEARCH
function restart() { render(); }
===
function restart() { location.reload(); }
>>>REPLACE"""

GOOD_SI_PATCH = """<<<SEARCH
    function moveInvaders(dt) {
      // BUG: the formation drifts off the right edge instead of reversing,
      // dropping and speeding up. Fix this function only.
      for (var i = 0; i < invaders.length; i++) {
        invaders[i].x += invaders[i].vx * dt;
      }
    }
===
    function moveInvaders(dt) {
      var edge = false;
      for (var i = 0; i < invaders.length; i++) {
        invaders[i].x += invaders[i].vx * dt;
        if (invaders[i].x < 20 || invaders[i].x > W - 20) edge = true;
      }
      if (edge) {
        for (var i = 0; i < invaders.length; i++) {
          invaders[i].vx = -invaders[i].vx;
          invaders[i].y += 12;
        }
        invaderSpeed *= 1.06;
        for (var i = 0; i < invaders.length; i++) {
          invaders[i].vx = Math.sign(invaders[i].vx) * invaderSpeed;
        }
      }
    }
>>>REPLACE"""

# Drops a pixel per frame but never reverses or speeds up: still unplayable.
BAD_SI_PATCH = """<<<SEARCH
    function moveInvaders(dt) {
      // BUG: the formation drifts off the right edge instead of reversing,
      // dropping and speeding up. Fix this function only.
      for (var i = 0; i < invaders.length; i++) {
        invaders[i].x += invaders[i].vx * dt;
      }
    }
===
    function moveInvaders(dt) {
      for (var i = 0; i < invaders.length; i++) {
        invaders[i].x += invaders[i].vx * dt;
        invaders[i].y += 1;
      }
    }
>>>REPLACE"""

GOOD_HOST = "Ada wins with 12 points, and Sam takes a close second with 9. Well played, Sam."
BAD_HOST = "**Ada** wins with 12 points; Sam takes second with 9."

GOOD_SCRIPTURE = json.dumps(
    {
        "points": [
            {"reference": "John 1:1", "quote": "In the beginning was the Word"},
            {"reference": "v4", "quote": "the life was the light of men"},
            {"reference": "John 1:9", "quote": "That was the true Light"},
        ]
    }
)
BAD_SCRIPTURE = GOOD_SCRIPTURE.replace("In the beginning was the Word", "In the beginning was the deed")

GOOD_CALENDAR = json.dumps(
    {
        "tool": "CalendarRequest",
        "args": {
            "event_title": "Family movie night",
            "start": "2026-11-30T19:00:00",
            "reminder_minutes": 60,
        },
    }
)
BAD_CALENDAR = GOOD_CALENDAR.replace("2026-11-30T19:00:00", "2026-11-30T20:00:00")

GOOD_TIMER = json.dumps({"tool": "TimerRequest", "args": {"duration_s": 1500}})
BAD_TIMER = json.dumps({"tool": "TimerRequest", "args": {"duration_s": 900}})

GOOD_NOTE = json.dumps(
    {
        "tool": "NoteRequest",
        "args": {
            "action": "append",
            "note_id": "NOTE-9001",
            "text": "The garage door sensor is flaky.",
        },
    }
)
BAD_NOTE = GOOD_NOTE.replace("NOTE-9001", "NOTE-9002")

GOOD_VOICE = "The offsite backup runs at 03:15 tonight, and the spare key is in the blue planter."
BAD_VOICE = "**The backup is at 03:15, in the blue planter.**"

GOOD_RECALL = json.dumps({"backup_time": "03:15"})
BAD_RECALL = json.dumps({"backup_time": "04:15"})
GOOD_CORRECTION = json.dumps({"light_level": "55"})
BAD_CORRECTION = json.dumps({"light_level": "40"})


def test_daily_tier_is_registered_without_thinking_directives():
    daily = [task for task in BENCH.get_all_tasks() if task["id"].startswith("daily_")]
    assert [task["id"] for task in daily] == DAILY_IDS
    for task in daily:
        assert task["category"] == "Jarvis Daily"
        assert "/no_think" not in task["prompt"]
        assert "/think" not in task["prompt"]
        assert task["max_tokens"] >= 180
        # Sub-labels live in the label text, never in the category.
        assert ":" in task["label"]


@pytest.mark.parametrize(
    "task_id,scorer,good,bad",
    [
        ("daily_games_trivia_write", "grade_trivia_write", GOOD_TRIVIA, BAD_TRIVIA),
        ("daily_games_bible_trivia", "grade_bible_trivia", GOOD_BIBLE, BAD_BIBLE),
        ("daily_games_answer_judge", "grade_answer_judge", GOOD_JUDGE, BAD_JUDGE),
        ("daily_games_logic_checkers", "grade_functional_code", CHECKERS_SOLUTION, CHECKERS_BAD),
        ("daily_games_room_reducer", "grade_functional_code", REDUCER_SOLUTION, REDUCER_BAD),
        ("daily_games_html_fix", "grade_code_edit", GOOD_HTML_PATCH, BAD_HTML_PATCH),
        ("daily_games_space_invaders", "grade_code_edit", GOOD_SI_PATCH, BAD_SI_PATCH),
        ("daily_games_host_line", "grade_voice_reply", GOOD_HOST, BAD_HOST),
        ("daily_sermon_outline", "grade_scripture_grounded", GOOD_SCRIPTURE, BAD_SCRIPTURE),
        ("daily_write_calendar", "grade_tool_request", GOOD_CALENDAR, BAD_CALENDAR),
        ("daily_write_timer", "grade_tool_request", GOOD_TIMER, BAD_TIMER),
        ("daily_write_note", "grade_tool_request", GOOD_NOTE, BAD_NOTE),
        ("daily_voice_ttft", "grade_voice_reply", GOOD_VOICE, BAD_VOICE),
        ("daily_chat_memory_recall", "grade_decision_json", GOOD_RECALL, BAD_RECALL),
        ("daily_chat_memory_correction", "grade_decision_json", GOOD_CORRECTION, BAD_CORRECTION),
    ],
)
def test_every_daily_scorer_accepts_its_answer_and_rejects_a_bad_one(task_id, scorer, good, bad):
    assert _grade(task_id, scorer, good)["is_complete"] is True, task_id
    assert _grade(task_id, scorer, bad)["is_complete"] is False, task_id


# --------------------------------------------------------------------------
# Focused grader tests
# --------------------------------------------------------------------------


def test_trivia_write_rejects_a_flat_difficulty_spread():
    flat = json.loads(GOOD_TRIVIA)
    for item in flat:
        item["difficulty"] = 1
    result = _grade("daily_games_trivia_write", "grade_trivia_write", json.dumps(flat))
    assert result["difficulty_spread_ok"] is False
    assert result["is_complete"] is False


def test_trivia_write_rejects_an_answer_missing_from_the_fact_sheet():
    off_sheet = json.loads(GOOD_TRIVIA)
    off_sheet[1]["answers"] = ["maple syrup"]
    result = _grade("daily_games_trivia_write", "grade_trivia_write", json.dumps(off_sheet))
    assert result["answers_in_fact_sheet_ok"] is False
    assert result["is_complete"] is False


def test_bible_trivia_rejects_an_answer_that_is_not_in_the_cited_verse():
    wrong = json.loads(GOOD_BIBLE)
    wrong[1]["answers"] = ["the moon"]
    result = _grade("daily_games_bible_trivia", "grade_bible_trivia", json.dumps(wrong))
    assert result["answers_in_verse_ok"] is False
    assert result["is_complete"] is False


def test_bible_trivia_rejects_two_questions_on_the_same_verse():
    repeated = json.loads(GOOD_BIBLE)
    repeated[2]["reference"] = "John 1:1"
    repeated[2]["answers"] = ["the Word"]
    result = _grade("daily_games_bible_trivia", "grade_bible_trivia", json.dumps(repeated))
    assert result["distinct_references_ok"] is False
    assert result["is_complete"] is False


def test_answer_judge_verdicts_are_positional():
    task = _task("daily_games_answer_judge")
    swapped = json.dumps({"verdicts": [False, True, True, True, False, False, False, False]})
    result = BENCH.grade_answer_judge(swapped, task)
    assert result["expected_verdicts"] == [True, True, True, True, False, False, False, False]
    assert result["is_complete"] is False


def test_code_edit_requires_the_score_reset_in_the_patched_code():
    result = _grade("daily_games_html_fix", "grade_code_edit", GOOD_HTML_PATCH)
    assert result["block_found"] is True
    assert result["search_in_original"] is True
    assert result["expected_patterns_match"] is True
    assert result["keep_markers_ok"] is True
    assert result["is_complete"] is True


def test_code_edit_rejects_a_patch_that_does_not_touch_the_original():
    task = _task("daily_games_html_fix")
    stale = GOOD_HTML_PATCH.replace("function restart() { render(); }", "function restart() { go(); }")
    result = BENCH.grade_code_edit(stale, task)
    assert result["search_in_original"] is False
    assert result["is_complete"] is False


def test_code_edit_rejects_a_patch_that_drops_mobile_basics():
    task = _task("daily_games_html_fix")
    stripped = GOOD_HTML_PATCH.replace(
        "function restart() { score = 0; render(); }",
        "function restart() { score = 0; document.body.innerHTML = ''; render(); }",
    )
    result = BENCH.grade_code_edit(stripped, task)
    assert result["forbidden_absent"] is False
    assert result["is_complete"] is False


def test_host_line_must_name_both_players_and_the_score():
    too_generic = "Ada wins with 12 points. Great game, everyone."
    result = _grade("daily_games_host_line", "grade_voice_reply", too_generic)
    assert result["groups_ok"] is False
    assert result["is_complete"] is False


def test_calendar_write_uses_the_exact_local_start_time():
    task = _task("daily_write_calendar")
    # Same instant, but expressed in UTC: the prompt asks for local wall time.
    shifted = GOOD_CALENDAR.replace("2026-11-30T19:00:00", "2026-12-01T02:00:00")
    result = BENCH.grade_tool_request(shifted, task)
    assert result["is_complete"] is False


def test_voice_ttft_task_carries_the_facts_its_reply_must_repeat():
    task = _task("daily_voice_ttft")
    assert task["task_type"] == "voice_reply"
    assert task["required_groups"] == [["03:15"], ["planter"]]


def test_chat_memory_tasks_supply_a_message_history_not_a_single_prompt():
    recall = _task("daily_chat_memory_recall")
    correction = _task("daily_chat_memory_correction")
    assert isinstance(recall["messages"], list) and len(recall["messages"]) == 3
    assert isinstance(correction["messages"], list) and len(correction["messages"]) == 5
    assert recall["prompt"] == recall["messages"][-1]["content"]
    assert correction["messages"][2]["content"] == "Actually set it to 55 percent."


def test_chat_memory_correction_accepts_a_percent_suffixed_answer():
    task = _task("daily_chat_memory_correction")
    assert BENCH.grade_decision_json(json.dumps({"light_level": "55%"}), task)["is_complete"] is True
    assert BENCH.grade_decision_json(json.dumps({"light_level": "40%"}), task)["is_complete"] is False


def test_decision_value_accepts_a_percent_suffix_only_for_numeric_expectations():
    assert BENCH._decision_value_matches("55%", "55") is True
    assert BENCH._decision_value_matches("55%", "absent") is False


def test_messages_to_prompt_flattens_the_whole_conversation():
    messages = [
        {"role": "system", "content": "You are Jarvis."},
        {"role": "assistant", "content": "Noted."},
        {"role": "user", "content": "What time?"},
    ]
    flattened = BENCH._messages_to_prompt(messages)
    assert "System: You are Jarvis." in flattened
    assert "Assistant: Noted." in flattened
    assert "User: What time?" in flattened


def test_guardian_ocr_is_a_todo_that_names_why_it_cannot_run():
    task = _task("daily_guardian_ocr")
    assert task["task_type"] == "skipped_todo"
    assert "image transport" in task["skip_reason"]


# --------------------------------------------------------------------------
# Runner: repeats, pass rates, message transport, skipped tasks
# --------------------------------------------------------------------------


def _make_bench(tmp_path) -> SharedLLMModelBenchmark:
    bench = SharedLLMModelBenchmark()
    bench.RESULTS_DIR = tmp_path / "results"
    bench.MODELS_DIR = tmp_path / "results" / "models"
    bench.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    bench.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    return bench


@pytest.mark.asyncio
async def test_repeats_keep_every_attempt_and_report_a_pass_rate(tmp_path):
    bench = _make_bench(tmp_path)
    responses = [GOOD_HOST, BAD_HOST, GOOD_HOST]
    calls: list[int] = []

    async def fake_query(model, use_proxy, prompt, max_tokens=4000, **kwargs):
        calls.append(1)
        return {
            "success": True,
            "latency": 0.01,
            "response": responses[len(calls) - 1],
            "tokens_generated": 12,
            "error": None,
        }

    with patch.object(bench, "query_model", new=fake_query):
        results = await bench.run_shared_llm_benchmarks(
            models=["test-model"],
            use_proxy=False,
            task_ids=["daily_games_host_line"],
            repeats=3,
        )

    assert len(calls) == 3
    record = results["results"][0]
    assert [task["attempt"] for task in record["tasks"]] == [1, 2, 3]
    assert [task["success"] for task in record["tasks"]] == [True, False, True]
    assert record["pass_rates"]["daily_games_host_line"] == {
        "passed": 2,
        "total": 3,
        "pass_rate": pytest.approx(2 / 3),
    }


@pytest.mark.asyncio
async def test_repeats_default_to_one_attempt(tmp_path):
    bench = _make_bench(tmp_path)

    async def fake_query(model, use_proxy, prompt, max_tokens=4000, **kwargs):
        return {
            "success": True,
            "latency": 0.01,
            "response": GOOD_HOST,
            "tokens_generated": 12,
            "error": None,
        }

    with patch.object(bench, "query_model", new=fake_query):
        results = await bench.run_shared_llm_benchmarks(
            models=["test-model"],
            use_proxy=False,
            task_ids=["daily_games_host_line"],
        )

    record = results["results"][0]
    assert len(record["tasks"]) == 1
    assert record["tasks"][0]["attempt"] == 1
    assert record["pass_rates"]["daily_games_host_line"]["pass_rate"] == 1.0


@pytest.mark.asyncio
async def test_a_multiturn_task_sends_its_messages_to_the_model(tmp_path):
    bench = _make_bench(tmp_path)
    captured: dict[str, object] = {}

    async def fake_query(model, use_proxy, prompt, max_tokens=4000, **kwargs):
        captured["messages"] = kwargs.get("messages")
        captured["prompt"] = prompt
        return {
            "success": True,
            "latency": 0.01,
            "response": GOOD_RECALL,
            "tokens_generated": 8,
            "error": None,
        }

    with patch.object(bench, "query_model", new=fake_query):
        results = await bench.run_shared_llm_benchmarks(
            models=["test-model"],
            use_proxy=False,
            task_ids=["daily_chat_memory_recall"],
        )

    messages = captured["messages"]
    assert isinstance(messages, list) and len(messages) == 3
    assert [message["role"] for message in messages] == ["user", "assistant", "user"]
    assert captured["prompt"] == messages[-1]["content"]
    assert results["results"][0]["tasks"][0]["success"] is True


@pytest.mark.asyncio
async def test_a_skipped_todo_task_is_recorded_but_never_sent_to_the_model(tmp_path):
    bench = _make_bench(tmp_path)

    async def fake_query(model, use_proxy, prompt, max_tokens=4000, **kwargs):
        raise AssertionError("a skipped task must not reach the model")

    with patch.object(bench, "query_model", new=fake_query):
        results = await bench.run_shared_llm_benchmarks(
            models=["test-model"],
            use_proxy=False,
            task_ids=["daily_guardian_ocr"],
        )

    record = results["results"][0]
    task_result = record["tasks"][0]
    assert task_result["skipped"] is True
    assert "image transport" in task_result["skip_reason"]
    assert task_result["training_eligible"] is False
    assert task_result["exclusion_reason"] == "skipped"
    assert "daily_guardian_ocr" not in record["pass_rates"]


def test_the_run_api_forwards_repeats_to_the_benchmark_thread(monkeypatch):
    # This test asserts the legacy in-process thread path; the production
    # default is the out-of-process runner, which enqueues instead.
    monkeypatch.setenv("BENCHMARK_RUNNER_MODE", "thread")
    captured: dict[str, object] = {}

    class FakeThread:
        def __init__(self, target=None, args=(), daemon=None):
            captured["target"] = target
            captured["args"] = args

        def start(self):
            return None

    app.config["TESTING"] = True
    with active_run_lock:
        active_run["status"] = "idle"
    with app.test_client() as client, patch("web.app.threading.Thread", FakeThread):
        response = client.post(
            "/api/run/shared_llm",
            json={"models": ["test-model"], "use_proxy": False, "repeats": 4},
        )
        assert response.status_code == 200
        assert captured["args"][6] == 4

        with active_run_lock:
            active_run["status"] = "idle"
        client.post(
            "/api/run/shared_llm",
            json={"models": ["test-model"], "use_proxy": False},
        )
        assert captured["args"][6] == 1
