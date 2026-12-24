"""A model with several lanes keeps one free for people, and nobody loses work while a lane is free."""

import asyncio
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
