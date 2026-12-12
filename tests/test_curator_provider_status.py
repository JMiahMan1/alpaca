"""Provider registry: hash-only credentials, ranked evidence, quota pollers."""

from __future__ import annotations

import time
from datetime import UTC

from curator.provider_status import (
    PROVIDER_SPECS,
    ProviderRegistry,
    classify_http_status,
    credential_hash,
    poll_openrouter,
    poll_orcarouter,
    poll_provider,
    redact,
)
from curator.store import Store
from tests.curator_fakes import FakeHttpResponse


def test_registry_never_stores_or_returns_a_key_value(tmp_path):
    store = Store(tmp_path / "curator.db")
    registry = ProviderRegistry(store)
    registry.register_account("openrouter", label="primary", secret="sk-secret-value")
    rows = store.fetchall("SELECT * FROM provider_accounts")
    assert rows and rows[0]["credential_ref"] == "openrouter:primary"
    assert rows[0]["credential_hash"] == credential_hash("sk-secret-value")
    assert "sk-secret-value" not in str(rows[0])
    report = registry.provider_report("openrouter")
    assert "sk-secret-value" not in str(report)
    assert report["accounts"][0]["label"] == "primary"
    store.close()


def test_registered_secret_changes_are_hash_compared_only(tmp_path):
    store = Store(tmp_path / "curator.db")
    registry = ProviderRegistry(store)
    first = registry.register_account("openrouter", label="primary", secret="key-one")
    same = registry.register_account("openrouter", label="primary", secret="key-one")
    assert first == same
    second = registry.register_account("openrouter", label="primary", secret="key-two")
    assert second == first
    row = store.fetchone("SELECT credential_hash FROM provider_accounts WHERE id=?", (first,))
    assert row["credential_hash"] == credential_hash("key-two")
    store.close()


def test_one_active_credential_per_integration(tmp_path):
    store = Store(tmp_path / "curator.db")
    registry = ProviderRegistry(store)
    first = registry.register_account("opencode", label="owner", secret="a")
    second = registry.register_account("opencode", label="runner", secret="b", active=False)
    assert registry.active_account("opencode")["id"] == first
    registry.set_active("opencode", second)
    assert registry.active_account("opencode")["id"] == second
    assert len(registry.accounts("opencode")) == 2
    store.close()


def test_ranked_status_prefers_api_over_probe_and_drops_stale(tmp_path):
    store = Store(tmp_path / "curator.db")
    registry = ProviderRegistry(store)
    account = registry.register_account("openrouter", label="primary", secret="k")
    registry.record_status(account, source="probe", remaining={"free_requests_remaining": 3},
                           observed_at=_iso(time.time() - 60))
    registry.record_status(account, source="api", remaining={"paid_credit_usd": 4.5},
                           observed_at=_iso(time.time() - 30))
    best = registry.ranked_status("openrouter")
    assert best is not None and best.source == "api"
    assert best.remaining()["paid_credit_usd"] == 4.5
    report = registry.provider_report("openrouter")
    assert report["source"] == "api" and report["remaining"]["paid_credit_usd"] == 4.5
    store.close()


def test_a_stale_snapshot_loses_to_a_fresher_probe(tmp_path):
    store = Store(tmp_path / "curator.db")
    registry = ProviderRegistry(store)
    account = registry.register_account("nvidia", label="shared", secret="k")
    registry.record_status(account, source="api", remaining={"x": 1}, observed_at=_iso(time.time() - 8 * 3600))
    registry.record_status(account, source="probe", remaining={"x": 2}, observed_at=_iso(time.time() - 60))
    best = registry.ranked_status("nvidia")
    assert best is not None and best.source == "probe"
    store.close()


def test_openrouter_poll_reads_credits_and_free_headers_from_the_429_body(tmp_path):
    recorded: list[tuple[dict, str | None, str]] = []

    def http_get(url, headers=None, timeout=0.0):
        if url.endswith("/credits"):
            return FakeHttpResponse(200, '{"data": {"total_credits": 10.0, "total_usage": 3.25}}', {})
        return FakeHttpResponse(200, "{}", {})

    def http_post(url, body=None, headers=None, timeout=0.0):
        return FakeHttpResponse(
            429,
            '{"error": {"message": "rate limited", "metadata": {"headers":'
            ' {"X-RateLimit-Limit": "1000", "X-RateLimit-Remaining": "42"}}}}',
            {},
        )

    result = poll_openrouter(
        "sk-test",
        http_get,
        http_post,
        now_epoch=1_764_720_000.0,
        record=lambda remaining, reset_at, source: (
            recorded.append((remaining, reset_at, source)) or "pstat_1"
        ),
    )
    assert result["remaining"]["paid_credit_usd"] == 6.75
    assert result["remaining"]["free_requests_limit"] == "1000"
    assert result["remaining"]["free_requests_remaining"] == "42"
    # A 429 without a better timestamp resets the free daily group at 00:00 UTC.
    assert result["reset_at"].endswith("T00:00:00+00:00")
    assert recorded and recorded[0][2] in {"api", "header"}


def test_orcarouter_poll_reads_key_limits(tmp_path):
    def http_get(url, headers=None, timeout=0.0):
        return FakeHttpResponse(200, '{"data": {"limit": 5.0, "limit_remaining": 2.5}}', {})

    result = poll_orcarouter("sk-test", http_get)
    assert result["source"] == "api"
    assert result["remaining"]["daily_limit_remaining"] == 2.5
    assert result["remaining"]["daily_limit"] == 5.0


def test_providers_without_a_quota_api_report_probe_only(tmp_path):
    result = poll_provider("opencode", None, lambda *a, **k: FakeHttpResponse(200, "{}", {}))
    assert result["source"] == "probe"
    assert result["remaining"] == {}


def test_a_cloudflare_1010_is_a_user_agent_block_not_an_auth_failure():
    state, code = classify_http_status(403, '{"errors": [{"code": 1010}]}', {})
    assert (state, code) == ("unavailable", "user_agent_blocked")
    state, code = classify_http_status(401, '{"error": "api_key_expired"}', {})
    assert (state, code) == ("unavailable", "auth_failed")


def test_redaction_strips_credential_shaped_substrings():
    text = "Authorization: Bearer sk-abcdef123456 and api_key=supersecretvalue failed"
    cleaned = redact(text)
    assert "sk-abcdef123456" not in cleaned
    assert "supersecretvalue" not in cleaned
    assert "[redacted]" in cleaned


def test_every_spec_has_a_free_group():
    for provider, spec in PROVIDER_SPECS.items():
        assert spec["free_group"], provider


def _iso(epoch: float) -> str:
    from datetime import datetime

    return datetime.fromtimestamp(epoch, tz=UTC).isoformat(timespec="seconds")


def test_probe_output_classification_reads_the_curator_error_texts():
    from curator.probes import classify_output

    trial = (
        "You are using a Trial key, which is limited to 1000 API calls / month. "
        "You can continue to use the Trial key for free or upgrade to a Production key with higher rate limits"
    )
    outcome = classify_output(trial, 1)
    assert outcome.state in ("quota_exhausted", "rate_limited")
    assert outcome.state != "paid_only"
    withdrawn = (
        "Error: cohere/north-mini-code:free is no longer available on OpenRouter: "
        "no provider serves this model anymore"
    )
    assert classify_output(withdrawn, 1).state == "unavailable"
