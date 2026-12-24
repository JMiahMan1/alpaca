"""A model with several lanes keeps one free for people, and nobody loses work while a lane is free."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tests.test_proxy_queueing import _clean_proxy_state, alpaca_proxy  # noqa: F401  (autouse fixture)

LOW, NORMAL, HIGH = alpaca_proxy.PRIORITY_LOW, alpaca_proxy.PRIORITY_NORMAL, alpaca_proxy.PRIORITY_HIGH


@pytest.fixture
def lanes(monkeypatch):
    """A loaded model with N lanes; ``busy`` holds the priorities of the requests running on it."""

    def make(total: int, busy: list[int]):
        monkeypatch.setattr(alpaca_proxy, "router_model_state", AsyncMock(return_value="loaded"))
        slots = [{"id": i, "is_processing": i < len(busy)} for i in range(total)]
        monkeypatch.setattr(alpaca_proxy, "_fetch_model_slots", AsyncMock(return_value=slots))
        alpaca_proxy._slot_capacity_cache["m"] = total
        alpaca_proxy.active_requests["m"] = len(busy)
        return [
            alpaca_proxy.register_inflight_request("m", f"r{i}", p, "opencode", endpoint_format="openai")
            for i, p in enumerate(busy)
        ]

    yield make
    alpaca_proxy._inflight_by_backend.clear()


async def _ask(priority: int) -> bool:
    return await alpaca_proxy.wait_for_slot("m", timeout=0.3, priority=priority, request_id="new", request_source="x")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("total", "busy", "priority", "admitted"),
    [
        (2, [], LOW, True),  # nobody there: background work may start
        (2, [LOW], LOW, False),  # the last lane stays free
        (2, [NORMAL], LOW, False),
        (3, [LOW], LOW, True),
        (3, [LOW, LOW], LOW, False),
        (2, [LOW], NORMAL, True),  # a person may take it
        (2, [LOW], HIGH, True),
        (1, [], LOW, True),  # a model with one lane works as before
    ],
)
async def test_background_work_leaves_the_last_lane(lanes, total, busy, priority, admitted):
    lanes(total, busy)
    assert await _ask(priority) is admitted


@pytest.mark.asyncio
async def test_a_voice_question_cancels_nothing_while_a_lane_is_free(lanes):
    (coding,) = lanes(2, [LOW])
    assert await _ask(HIGH) is True
    assert not coding.abort_event.is_set()


@pytest.mark.asyncio
@pytest.mark.parametrize("known", [True, False])
async def test_a_voice_question_still_gets_a_lane_when_all_are_taken(lanes, known):
    chat, coding = lanes(2, [NORMAL, LOW])
    if not known:  # just after a restart the number of lanes is not known yet
        alpaca_proxy._slot_capacity_cache.clear()
    await _ask(HIGH)
    assert coding.abort_event.is_set()
    assert not chat.abort_event.is_set()


@pytest.mark.asyncio
async def test_a_benchmark_may_use_every_lane(lanes, monkeypatch):
    lanes(2, [LOW])
    monkeypatch.setattr(alpaca_proxy, "get_benchmark_state", lambda: {"active": True})
    assert alpaca_proxy.keeps_last_lane_free(2, 1, LOW) is False


@pytest.mark.asyncio
async def test_waiting_background_work_starts_when_a_lane_opens(lanes, monkeypatch):
    lanes(2, [LOW])
    waiting = asyncio.create_task(
        alpaca_proxy.wait_for_slot("m", timeout=5, priority=LOW, request_id="next", request_source="x")
    )
    await asyncio.sleep(0.1)
    assert not waiting.done()
    monkeypatch.setattr(
        alpaca_proxy, "_fetch_model_slots", AsyncMock(return_value=[{"is_processing": False}, {"is_processing": False}])
    )
    alpaca_proxy._release_active_slot_sync("m", "r0")
    assert await waiting is True


@pytest.mark.asyncio
async def test_a_known_free_lane_is_given_without_asking_the_engine(lanes):
    lanes(2, [LOW])
    assert await _ask(HIGH) is True
    alpaca_proxy._fetch_model_slots.assert_not_awaited()


@pytest.fixture
def priority():
    token = alpaca_proxy._CURRENT_REQUEST_PRIORITY.set(NORMAL)
    yield alpaca_proxy._CURRENT_REQUEST_PRIORITY.set
    alpaca_proxy._CURRENT_REQUEST_PRIORITY.reset(token)


@pytest.mark.parametrize(
    ("total", "who", "lane"),
    [(2, LOW, 1), (2, NORMAL, 0), (2, HIGH, 0), (2, alpaca_proxy.PRIORITY_KEEPER, 0), (1, LOW, None), (1, HIGH, None)],
)
def test_background_work_stays_out_of_the_voice_assistants_lane(lanes, priority, total, who, lane):
    lanes(total, [])
    priority(who)
    chat = alpaca_proxy.build_chat_payload({"messages": [{"role": "user", "content": "hi"}]}, "m")
    generate = alpaca_proxy.build_generate_payload({"prompt": "hi"}, "m")
    assert chat.get("id_slot") == lane
    assert generate.get("id_slot") == lane


@pytest.mark.parametrize(
    ("total", "busy", "may_warm"),
    [
        (2, [], True),
        (2, [LOW], True),  # the other lane is free, so the long prompt is read beside it
        (2, [NORMAL], False),
        (2, [LOW, LOW], False),
        (1, [LOW], False),
    ],
)
def test_the_prompt_keeper_works_beside_background_work(lanes, total, busy, may_warm):
    lanes(total, busy)
    assert alpaca_proxy._only_background_work() is may_warm
    assert alpaca_proxy._has_non_keeper_work("m") is not may_warm


def test_somebody_waiting_goes_before_the_prompt_keeper(lanes):
    lanes(2, [LOW])
    alpaca_proxy._enqueue_slot_waiter("m", LOW)
    assert alpaca_proxy._has_non_keeper_work("m") is False
    alpaca_proxy._enqueue_slot_waiter("m", NORMAL)
    assert alpaca_proxy._has_non_keeper_work("m") is True


@pytest.mark.parametrize(("total", "who", "stale"), [(2, LOW, False), (2, NORMAL, True), (1, LOW, True)])
def test_only_work_in_the_shared_lane_asks_for_a_new_warm_up(lanes, monkeypatch, total, who, stale):
    lanes(total, [])
    entry = {"stale": False}
    monkeypatch.setattr(alpaca_proxy, "_kept_prompts", {"k": entry})
    alpaca_proxy.note_shared_lane_used(SimpleNamespace(headers={}, state=SimpleNamespace(request_priority=who)))
    assert entry["stale"] is stale


@pytest.mark.parametrize(("who", "kept"), [(LOW, 0), (NORMAL, 1)])
def test_a_coding_agents_prompt_never_replaces_the_kept_one(lanes, monkeypatch, who, kept):
    lanes(2, [])
    monkeypatch.setattr(alpaca_proxy, "PROMPT_KEEPER", True)
    monkeypatch.setattr(alpaca_proxy, "_kept_prompts", alpaca_proxy.OrderedDict())
    body = {"model": "m", "messages": [{"role": "system", "content": "x" * 9000}, {"role": "user", "content": "hi"}]}
    request = SimpleNamespace(headers={}, state=SimpleNamespace(request_priority=who, request_source="x"))
    alpaca_proxy.note_long_system_prompt("/api/chat", body, request)
    assert len(alpaca_proxy._kept_prompts) == kept


@pytest.mark.parametrize(("busy", "lane"), [([LOW], 0), ([NORMAL], None)])
def test_a_person_gets_the_first_lane_while_no_other_person_has_it(lanes, priority, busy, lane):
    lanes(2, busy)
    alpaca_proxy.register_inflight_request("m", "own", HIGH, "voice/assistant")
    priority(HIGH)
    assert alpaca_proxy.lane_for_request("m") == lane


@pytest.mark.asyncio
@pytest.mark.parametrize(("size", "known"), [(262144, 262144), (0, None)])
async def test_a_context_size_of_zero_means_unknown(monkeypatch, size, known):
    asked = []

    class Client:
        async def get(self, url, timeout=None):
            asked.append(url)
            return SimpleNamespace(status_code=200, json=lambda: {"default_generation_settings": {"n_ctx": size}})

    monkeypatch.setattr(alpaca_proxy, "client_httpx", Client())
    assert await alpaca_proxy._get_loaded_model_ctx(backend_model="m--latest") == known
    assert asked[0].endswith("/props?model=m--latest&autoload=false")


VOICE = alpaca_proxy.PRIORITY_VOICE


@pytest.mark.parametrize(
    ("source", "header", "expected"),
    [
        ("voice/assistant", "100", VOICE),
        ("voice/assistant", None, VOICE),
        ("shared-llm/bible", "100", HIGH),
        ("shared-llm/bible", None, HIGH),
        ("shared-llm/beloved", None, HIGH),
        ("shared-llm/bible-import", "low", LOW),
        ("shared-llm/app", None, NORMAL),
        ("opencode", None, LOW),
    ],
)
def test_voice_first_then_the_bible_then_the_rest(source, header, expected):
    headers = {"x-priority": header} if header else {}
    request = SimpleNamespace(headers=headers, state=SimpleNamespace(request_source=source))
    assert alpaca_proxy.resolve_request_priority(request, {}) == expected
    assert NORMAL < HIGH < VOICE < alpaca_proxy.PRIORITY_CRITICAL


@pytest.mark.parametrize(("busy", "lane"), [([], 1), ([LOW], 0), ([HIGH], None)])
def test_a_bible_question_leaves_the_voice_assistants_lane_alone_when_it_can(lanes, priority, busy, lane):
    lanes(2, busy)
    alpaca_proxy.register_inflight_request("m", "own", HIGH, "shared-llm/bible")
    priority(HIGH)
    token = alpaca_proxy._CURRENT_REQUEST_SOURCE.set("shared-llm/bible")
    try:
        assert alpaca_proxy.lane_for_request("m") == lane
    finally:
        alpaca_proxy._CURRENT_REQUEST_SOURCE.reset(token)
