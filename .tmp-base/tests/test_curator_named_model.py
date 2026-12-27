"""A refusal can name another model than the one asked: "latest" names stand for a real model."""

from __future__ import annotations

import pytest

from curator.router import named_model
from curator.store import Store, get_cooling_routes, record_route_failure
from tests.curator_fakes import route_row, seed_route

LIMIT = "limit exceeded for model gemini-3.8-flash (limit: 20 requests per day)"


@pytest.mark.parametrize(("text", "name"), [
    (LIMIT, "gemini-3.8-flash"),
    ("Quota exceeded for metric: free_tier_requests, limit: 20, model: gemini-3.8-flash\nPlease retry", "gemini-3.8-flash"),
    ("rate limit for model 'google/gemini-3.8-flash'.", "gemini-3.8-flash"),
    ("The model is overloaded, try again in 20 seconds", ""),
    ("this model has 20 requests per day", ""),
    ("", ""),
])
def test_the_model_a_refusal_names(text, name):
    assert named_model(text) == name


@pytest.fixture
def ids(tmp_path):
    store = Store(tmp_path / "curator.db")
    names = ("google/gemini-flash-latest", "google/gemini-3.8-flash", "google/gemini-4-carbon", "openrouter/google/gemini-3.8-flash")
    rows = {name: route_row(name, family=name) for name in names}
    for row in rows.values():
        seed_route(store, str(row["id"]), provider_id=str(row["provider_id"]), native_id=str(row["native_id"]), model_id=str(row["model_id"]))
    yield store, rows
    store.close()


def _refused(store, row, state, detail):
    return record_route_failure(store, row["id"], row["model_id"], row["provider_id"], None, state, 1000.0, detail=detail)


def test_the_real_model_rests_too_and_only_on_the_same_service(ids):
    store, rows = ids
    asked, real = rows["google/gemini-flash-latest"], rows["google/gemini-3.8-flash"]
    assert _refused(store, asked, "quota_exhausted", LIMIT) == real["id"]
    assert set(get_cooling_routes(store, 1001.0)) == {asked["id"], real["id"]}


@pytest.mark.parametrize(("state", "detail"), [
    ("quota_exhausted", "daily limit reached"),
    ("quota_exhausted", "limit exceeded for model gemini-9-unknown"),
    ("transport_error", LIMIT),
])
def test_nothing_else_rests_without_a_clear_name(ids, state, detail):
    store, rows = ids
    assert _refused(store, rows["google/gemini-flash-latest"], state, detail) is None
    assert rows["google/gemini-3.8-flash"]["id"] not in get_cooling_routes(store, 1001.0)
