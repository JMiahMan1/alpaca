"""A model whose free share is nothing gets no job, is asked again cheaply, and comes back by itself."""

import time

import pytest

from curator.api import CuratorAPI
from curator.catalog import Catalog
from curator.policy import Constraints, eligible_free_routes
from curator.probes import ProbeOutcome, classify_output
from curator.provider_status import classify_http_status
from curator.server import create_app
from curator.store import Store
from tests.test_curator_free_tiers import route_from_native

GOOGLE = ("You exceeded your current quota. * Quota exceeded for metric: generate_content_free_tier_requests, limit: {},"
          " model: gemini-x. Please retry in 40s.")


@pytest.mark.parametrize("status,body,provider,state", [
    (429, GOOGLE.format(0), "google", "paid_only"),
    (429, GOOGLE.format(20), "google", "quota_exhausted"),
    (429, GOOGLE.format("0.5"), "google", "quota_exhausted"),
    (403, "Model @cf/a/b is not available on the Workers Free plan. Upgrade to access this model", "cloudflare-workers-ai", "paid_only"),
    (403, "forbidden", "cloudflare-workers-ai", "unavailable"),
])
def test_nothing_for_free_is_not_the_same_as_used_up(status, body, provider, state):
    assert classify_http_status(status, body, provider=provider)[0] == state


@pytest.mark.parametrize("limit,state", [("16000", "rate_limited"), ("0", "paid_only")])
def test_an_offer_to_upgrade_does_not_make_a_free_model_a_paid_one(limit, state):
    said = (f"! retrying (attempt 3): Rate limit exceeded for model gemma-4 (limit: {limit} input tokens per minute on Free Tier)."
            " Please retry in 46s or upgrade your tier at https://example.test/rate-limit.\n> a\n> b\n> c\nError: Session interrupted: user")
    assert classify_output(said, 1).state == state


def test_a_model_that_asks_for_credit_is_not_free(curator):
    route = curator.catalog.routes()[0]
    curator.probes.record_direct(str(route["id"]), "text", ProbeOutcome("credit_error", "credit_error", "Add usage credits"))
    assert not _may_work(curator)


@pytest.fixture
def curator(tmp_path, monkeypatch):
    monkeypatch.setenv("CURATOR_FREE_TIER_ACCOUNTS", "google")
    store = Store(tmp_path / "test.db")
    Catalog(store).reconcile([route_from_native("google/gemini-x")])
    yield CuratorAPI(store)
    store.close()


def _may_work(curator, later=0.0):
    routes = curator.catalog.routes()
    wanted = Constraints(privacy="dev")
    return bool(eligible_free_routes(routes, {}, wanted, purpose="chat", now_epoch=time.time() + later)[0])


def test_it_gets_no_job_until_a_short_question_is_answered(curator, monkeypatch, tmp_path):
    route = curator.catalog.routes()[0]
    assert _may_work(curator)
    curator.probes.record_direct(str(route["id"]), "text", ProbeOutcome("paid_only", "no_free_share", "limit: 0"))
    assert not _may_work(curator) and not _may_work(curator, 20 * 60), "a quarter of an hour does not make it free"
    assert _may_work(curator, 2 * 3600), "nobody asked for two hours: it is tried rather than forgotten"

    asked, answer = [], ["paid_only"]

    def ask(_self, row):
        asked.append(row["native_id"])
        outcome = ProbeOutcome(answer[0], "", "")
        curator.probes.record_direct(str(row["id"]), "text", outcome)
        return outcome

    monkeypatch.setattr(type(curator.probes), "_get_provider_endpoint_and_key", lambda _self, _provider: ("http://x", "k"))
    monkeypatch.setattr(type(curator.probes), "probe_direct_text", ask)
    look = create_app(curator, brief_dir=tmp_path / "briefs").state.availability_pass
    plan: dict[str, float] = {}
    now = time.time()
    for minute in range(61):
        look(plan, now, now=now + 60 * minute)
    assert len(asked) == 0, "a freshly marked paid_only route is not hammered during its 6-hour backoff"
    answer[0] = "ok"
    later = now + 6 * 3600 + 60
    look(plan, later, now=later)
    assert len(asked) == 1
    assert _may_work(curator)
    count = len(asked)
    even_later = now + 7 * 3600
    look(plan, even_later, now=even_later)
    assert len(asked) == count, "an open model is not asked"
