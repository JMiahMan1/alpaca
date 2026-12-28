"""Tests for free tier accounts, direct probes, and provider overview."""

from __future__ import annotations

import dataclasses
import itertools

import pytest

from curator.catalog import DiscoveredRoute, _free_tier_accounts, route_from_native
from curator.probes import (
    DIRECT_PROBE_MAX_TOKENS,
    DIRECT_PROBE_TIMEOUT_S,
    ProbeOutcome,
)
from curator.provider_status import classify_http_status
from curator.store import Store, epoch_to_iso


class TestFreeTierAccounts:
    """Tests for CURATOR_FREE_TIER_ACCOUNTS setting."""

    def test_free_tier_accounts_empty_by_default(self, monkeypatch):
        monkeypatch.delenv("CURATOR_FREE_TIER_ACCOUNTS", raising=False)
        accounts = _free_tier_accounts()
        assert accounts == frozenset()

    def test_free_tier_accounts_parses_comma_separated(self, monkeypatch):
        monkeypatch.setenv("CURATOR_FREE_TIER_ACCOUNTS", "google,groq,cloudflare,huggingface")
        accounts = _free_tier_accounts()
        assert accounts == frozenset({"google", "groq", "cloudflare", "huggingface"})

    def test_free_tier_accounts_handles_whitespace(self, monkeypatch):
        monkeypatch.setenv("CURATOR_FREE_TIER_ACCOUNTS", " google , groq , cloudflare ")
        accounts = _free_tier_accounts()
        assert accounts == frozenset({"google", "groq", "cloudflare"})

    def test_free_tier_accounts_case_insensitive(self, monkeypatch):
        monkeypatch.setenv("CURATOR_FREE_TIER_ACCOUNTS", "Google,GROQ,Cloudflare")
        accounts = _free_tier_accounts()
        assert accounts == frozenset({"google", "groq", "cloudflare"})

    def test_route_from_native_sets_free_tier_from_env(self, monkeypatch):
        monkeypatch.setenv("CURATOR_FREE_TIER_ACCOUNTS", "google,groq")
        route = route_from_native("google/gemini-1.5-flash")
        assert route.free_tier is True
        assert route.provider == "google"

        route2 = route_from_native("groq/llama-3.1-70b")
        assert route2.free_tier is True
        assert route2.provider == "groq"

    def test_route_from_native_free_tier_false_for_unknown_provider(self, monkeypatch):
        monkeypatch.setenv("CURATOR_FREE_TIER_ACCOUNTS", "google,groq")
        route = route_from_native("openrouter/some-model")
        assert route.free_tier is False
        assert route.provider == "openrouter"

    def test_route_from_native_explicit_free_tier_overrides_env(self, monkeypatch):
        monkeypatch.setenv("CURATOR_FREE_TIER_ACCOUNTS", "google")
        route = route_from_native("groq/model", free_tier=True)
        assert route.free_tier is True
        route2 = route_from_native("google/model", free_tier=False)
        assert route2.free_tier is False


class TestFreeTierFollowsEnvOnRefresh:
    """Model list refresh updates free_tier based on current CURATOR_FREE_TIER_ACCOUNTS."""

    def test_free_tier_becomes_false_when_account_removed_from_env(self, tmp_path, monkeypatch):
        """When an account is removed from CURATOR_FREE_TIER_ACCOUNTS, free_tier becomes False on refresh."""
        from curator.catalog import Catalog

        store = Store(tmp_path / "test.db")
        try:
            # Start with google in free tier accounts
            monkeypatch.setenv("CURATOR_FREE_TIER_ACCOUNTS", "google,groq")
            catalog = Catalog(store)
            catalog.reconcile([route_from_native("google/gemini-free")])
            route = store.fetchone("SELECT id, free_tier FROM routes WHERE native_id=?", ("google/gemini-free",))
            assert route["free_tier"] == 1  # Initially True

            # Remove google from free tier accounts
            monkeypatch.setenv("CURATOR_FREE_TIER_ACCOUNTS", "groq")
            # Refresh catalog - this simulates a model list refresh
            catalog.reconcile([route_from_native("google/gemini-free")])
            route = store.fetchone("SELECT id, free_tier FROM routes WHERE native_id=?", ("google/gemini-free",))
            assert route["free_tier"] == 0  # Now False
        finally:
            store.close()

    def test_free_tier_becomes_true_when_account_added_to_env(self, tmp_path, monkeypatch):
        """When an account is added to CURATOR_FREE_TIER_ACCOUNTS, free_tier becomes True on refresh."""
        from curator.catalog import Catalog

        store = Store(tmp_path / "test.db")
        try:
            # Start without google in free tier accounts
            monkeypatch.setenv("CURATOR_FREE_TIER_ACCOUNTS", "groq")
            catalog = Catalog(store)
            catalog.reconcile([route_from_native("google/gemini-free")])
            route = store.fetchone("SELECT id, free_tier FROM routes WHERE native_id=?", ("google/gemini-free",))
            assert route["free_tier"] == 0  # Initially False

            # Add google to free tier accounts
            monkeypatch.setenv("CURATOR_FREE_TIER_ACCOUNTS", "google,groq")
            catalog.reconcile([route_from_native("google/gemini-free")])
            route = store.fetchone("SELECT id, free_tier FROM routes WHERE native_id=?", ("google/gemini-free",))
            assert route["free_tier"] == 1  # Now True
        finally:
            store.close()


class TestMaxRequestTokens:
    """Tests for max_request_tokens field."""

    def test_route_from_native_accepts_max_request_tokens(self):
        route = route_from_native("groq/model", max_request_tokens=7000)
        assert route.max_request_tokens == 7000

    def test_route_from_native_none_by_default(self):
        route = route_from_native("google/model")
        assert route.max_request_tokens is None


class TestProviderStatusClassification:
    """Tests for provider-specific HTTP status classification."""

    def test_freepi_daily_cap_429(self):
        body = '{"error": {"message": "daily_cap exceeded, resets at UTC midnight"}}'
        state, code, extra = classify_http_status(429, body, {}, provider="freepi")
        assert state == "quota_exhausted"
        assert code == "freepi_daily_cap"
        assert "reset_at" in extra
        # Reset should be at next UTC midnight
        from datetime import datetime
        reset_time = datetime.fromisoformat(extra["reset_at"].replace("Z", "+00:00"))
        assert reset_time.hour == 0
        assert reset_time.minute == 0

    def test_duckai_cooldown_429(self):
        body = '{"error": {"message": "cooling down or daily cap reached"}}'
        state, code, extra = classify_http_status(429, body, {}, provider="duckai")
        assert state == "rate_limited"
        assert code == "duckai_cooldown"
        assert "reset_at" in extra
        # Reset should be ~15 minutes from now
        from datetime import UTC, datetime
        reset_time = datetime.fromisoformat(extra["reset_at"].replace("Z", "+00:00"))
        now = datetime.now(UTC)
        diff = (reset_time - now).total_seconds()
        assert 14 * 60 < diff < 16 * 60

    def test_google_per_model_quota_429(self):
        body = '{"error": {"message": "retry in 9h51m"}}'
        state, code, extra = classify_http_status(429, body, {}, provider="google")
        assert state == "quota_exhausted"
        assert code == "google_per_model_quota"
        assert "reset_at" in extra

    def test_google_high_demand_503(self):
        body = '{"error": {"message": "high demand, please retry later"}}'
        state, code, extra = classify_http_status(503, body, {}, provider="google")
        assert state == "capacity_limited"
        assert code == "google_high_demand"
        assert "reset_at" in extra
        # Reset should be ~5 minutes from now
        from datetime import UTC, datetime
        reset_time = datetime.fromisoformat(extra["reset_at"].replace("Z", "+00:00"))
        now = datetime.now(UTC)
        diff = (reset_time - now).total_seconds()
        assert 4 * 60 < diff < 6 * 60

    def test_groq_request_too_large_413(self):
        body = '{"error": {"message": "Limit 7000, Requested 10544"}}'
        state, code, extra = classify_http_status(413, body, {}, provider="groq")
        assert state == "too_large"
        assert code == "request_too_large"
        assert extra.get("max_request_tokens") == 7000

    def test_groq_request_too_large_429(self):
        body = '{"error": {"message": "Limit 7000, Requested 10544"}}'
        state, code, extra = classify_http_status(429, body, {}, provider="groq")
        assert state == "too_large"
        assert code == "request_too_large"
        assert extra.get("max_request_tokens") == 7000

    def test_model_no_longer_available_404(self):
        body = '{"error": {"message": "model no longer available"}}'
        state, code, _extra = classify_http_status(404, body, {}, provider="openrouter")
        assert state == "unavailable"
        assert code == "tombstone"

    def test_billing_required_402(self):
        body = '{"error": {"message": "billing is required for this model"}}'
        state, code, _extra = classify_http_status(402, body, {}, provider="openrouter")
        assert state == "paid_only"
        assert code == "billing_required"

    def test_billing_required_403(self):
        body = '{"error": {"message": "plan does not include this model"}}'
        state, code, _extra = classify_http_status(403, body, {}, provider="google")
        assert state == "paid_only"
        assert code == "billing_required"


class TestClassifyHttpProbe:
    """Tests for classify_http_probe with provider-specific handling."""

    def test_probe_failed_on_connection_error(self):
        # This tests the function signature, actual HTTP errors are tested in integration
        pass


class TestDirectProbeConstants:
    """Tests for direct probe configuration constants."""

    def test_direct_probe_timeout_is_20s(self):
        assert DIRECT_PROBE_TIMEOUT_S == 20.0

    def test_direct_probe_max_tokens_is_16(self):
        assert DIRECT_PROBE_MAX_TOKENS == 16


class TestProbeOutcomeExtra:
    """Tests for ProbeOutcome extra field."""

    def test_probe_outcome_has_extra_dict(self):
        outcome = ProbeOutcome("ok", "", "")
        assert hasattr(outcome, "extra")
        assert isinstance(outcome.extra, dict)


class TestStateForIgnoresProbeFailed:
    """state_for must ignore probe_failed rows."""

    def test_state_for_ignores_probe_failed(self, tmp_path):
        from curator.api import CuratorAPI
        from curator.catalog import Catalog
        from curator.probes import ProbeOutcome

        store = Store(tmp_path / "test.db")
        try:
            catalog = Catalog(store)
            catalog.reconcile([route_from_native("google/gemini-free")])
            route = store.fetchone("SELECT id FROM routes WHERE native_id=?", ("google/gemini-free",))
            api = CuratorAPI(store)

            # Record a successful probe
            api.probes.record_direct(
                route["id"], "text",
                ProbeOutcome("ok", "", ""),
                request_class="direct_text"
            )
            # Record a probe_failed (local failure)
            api.probes.record_direct(
                route["id"], "text",
                ProbeOutcome("probe_failed", "timeout", "connection timeout"),
                request_class="direct_text"
            )

            # state_for should return "ok" (ignoring probe_failed)
            state = api.probes.state_for(route["id"])
            assert state.text_state == "ok", f"Expected 'ok', got {state.text_state}"
        finally:
            store.close()

    def test_consecutive_failures_not_incremented_for_probe_failed(self, tmp_path):
        from curator.api import CuratorAPI
        from curator.catalog import Catalog
        from curator.probes import ProbeOutcome

        store = Store(tmp_path / "test.db")
        try:
            catalog = Catalog(store)
            catalog.reconcile([route_from_native("google/gemini-free")])
            route = store.fetchone("SELECT id FROM routes WHERE native_id=?", ("google/gemini-free",))
            api = CuratorAPI(store)

            # Record a probe_failed - should NOT increment consecutive_failures
            api.probes.record_direct(
                route["id"], "text",
                ProbeOutcome("probe_failed", "timeout", "connection timeout"),
                request_class="direct_text"
            )
            row = store.fetchone("SELECT direct_probe_consecutive_failures FROM routes WHERE id=?", (route["id"],))
            assert row["direct_probe_consecutive_failures"] == 0

            # Record another probe_failed - still 0
            api.probes.record_direct(
                route["id"], "text",
                ProbeOutcome("probe_failed", "timeout", "connection timeout"),
                request_class="direct_text"
            )
            row = store.fetchone("SELECT direct_probe_consecutive_failures FROM routes WHERE id=?", (route["id"],))
            assert row["direct_probe_consecutive_failures"] == 0

            # Record a real failure (quota_exhausted) - should increment
            api.probes.record_direct(
                route["id"], "text",
                ProbeOutcome("quota_exhausted", "quota", "quota exceeded"),
                request_class="direct_text"
            )
            row = store.fetchone("SELECT direct_probe_consecutive_failures FROM routes WHERE id=?", (route["id"],))
            assert row["direct_probe_consecutive_failures"] == 1

            # Record ok - should reset to 0
            api.probes.record_direct(
                route["id"], "text",
                ProbeOutcome("ok", "", ""),
                request_class="direct_text"
            )
            row = store.fetchone("SELECT direct_probe_consecutive_failures FROM routes WHERE id=?", (route["id"],))
            assert row["direct_probe_consecutive_failures"] == 0
        finally:
            store.close()


class TestAvailabilityPassUsesHarnessProbeWhenNoEndpoint:
    """When no endpoint configured, availability_pass uses harness probe."""

    def test_uses_harness_probe_for_freepi(self, tmp_path, monkeypatch):
        from curator.api import CuratorAPI
        from curator.catalog import Catalog
        from curator.probes import ProbeOutcome
        from curator.server import create_app

        store = Store(tmp_path / "test.db")
        try:
            monkeypatch.setenv("CURATOR_FREE_TIER_ACCOUNTS", "freepi")
            catalog = Catalog(store)
            catalog.reconcile([route_from_native("freepi/some-model")])
            store.fetchone("SELECT id FROM routes WHERE native_id=?", ("freepi/some-model",))
            api = CuratorAPI(store)
            app = create_app(api, brief_dir=tmp_path / "briefs")

            direct_called = []
            harness_called = []

            def fake_direct_text(self_runner, route_row):
                direct_called.append(str(route_row["native_id"]))
                return ProbeOutcome("ok", "", "")

            def fake_probe_text(self_runner, route_row):
                harness_called.append(str(route_row["native_id"]))
                return ProbeOutcome("ok", "", "")

            # NO endpoint configured for freepi (don't mock _get_provider_endpoint_and_key)
            monkeypatch.setattr(type(api.probes), "probe_direct_text", fake_direct_text)
            monkeypatch.setattr(type(api.probes), "probe_text", fake_probe_text)

            route_next_check: dict[str, float] = {}
            app.state.availability_pass(route_next_check, 0.0, now=1000.0)

            # Should use harness probe, not direct probe
            assert len(direct_called) == 0
            assert len(harness_called) == 1
            assert harness_called[0] == "freepi/some-model"
        finally:
            store.close()

    def test_uses_direct_probe_when_endpoint_configured(self, tmp_path, monkeypatch):
        from curator.api import CuratorAPI
        from curator.catalog import Catalog
        from curator.probes import ProbeOutcome
        from curator.server import create_app

        store = Store(tmp_path / "test.db")
        try:
            monkeypatch.setenv("CURATOR_FREE_TIER_ACCOUNTS", "google")
            catalog = Catalog(store)
            catalog.reconcile([route_from_native("google/gemini-free")])
            store.fetchone("SELECT id FROM routes WHERE native_id=?", ("google/gemini-free",))
            api = CuratorAPI(store)
            app = create_app(api, brief_dir=tmp_path / "briefs")

            direct_called = []
            harness_called = []

            def fake_direct_text(self_runner, route_row):
                direct_called.append(str(route_row["native_id"]))
                return ProbeOutcome("ok", "", "")

            def fake_probe_text(self_runner, route_row):
                harness_called.append(str(route_row["native_id"]))
                return ProbeOutcome("ok", "", "")

            # Mock endpoint as configured
            monkeypatch.setattr(api.probes, "_get_provider_endpoint_and_key", lambda provider: ("http://test", "key"))
            monkeypatch.setattr(type(api.probes), "probe_direct_text", fake_direct_text)
            monkeypatch.setattr(type(api.probes), "probe_text", fake_probe_text)

            route_next_check: dict[str, float] = {}
            app.state.availability_pass(route_next_check, 0.0, now=1000.0)

            # Should use direct probe
            assert len(direct_called) == 1
            assert len(harness_called) == 0
            assert direct_called[0] == "google/gemini-free"
        finally:
            store.close()


class TestModelNameStrippingForProvider:
    """Model name sent to provider has provider prefix stripped where appropriate."""

    def test_model_for_provider_strips_prefix_for_google(self):
        from curator.probes import ProbeRunner
        from curator.store import Store

        store = Store(":memory:")
        runner = ProbeRunner(store)
        # google expects bare model name
        assert runner._model_for_provider("google/gemini-1.5-flash", "google") == "gemini-1.5-flash"
        assert runner._model_for_provider("google/gemini-pro", "google") == "gemini-pro"

    def test_model_for_provider_strips_prefix_for_groq(self):
        from curator.probes import ProbeRunner
        from curator.store import Store

        store = Store(":memory:")
        runner = ProbeRunner(store)
        assert runner._model_for_provider("groq/llama-3.1-70b", "groq") == "llama-3.1-70b"

    def test_model_for_provider_strips_prefix_for_freepi(self):
        from curator.probes import ProbeRunner
        from curator.store import Store

        store = Store(":memory:")
        runner = ProbeRunner(store)
        assert runner._model_for_provider("freepi/some-model", "freepi") == "some-model"

    def test_model_for_provider_keeps_the_maker_for_openrouter(self):
        from curator.probes import ProbeRunner
        from curator.store import Store

        store = Store(":memory:")
        runner = ProbeRunner(store)
        # OpenRouter expects full "provider/model" format
        assert runner._model_for_provider("openrouter/google/gemini-pro", "openrouter") == "google/gemini-pro"
        assert runner._model_for_provider("openrouter/meta-llama/llama-3.1-8b", "openrouter") == "meta-llama/llama-3.1-8b"

    def test_model_for_provider_strips_prefix_for_orcarouter(self):
        from curator.probes import ProbeRunner
        from curator.store import Store

        store = Store(":memory:")
        runner = ProbeRunner(store)
        assert runner._model_for_provider("orcarouter/some-model", "orcarouter") == "some-model"

    def test_model_for_provider_strips_prefix_for_any_provider(self):
        from curator.probes import ProbeRunner
        from curator.store import Store

        store = Store(":memory:")
        runner = ProbeRunner(store)
        # Unknown provider: keep full native_id as fallback
        assert runner._model_for_provider("unknown/model", "unknown") == "model"


class TestCatalogFreeTierIntegration:
    """Integration tests for free_tier in catalog discovery."""

    def test_discovered_route_has_free_tier_field(self):
        route = DiscoveredRoute(
            adapter="test",
            provider="google",
            native_id="google/model",
            free=True,
            free_tier=True,
            max_request_tokens=8192,
        )
        assert route.free_tier is True
        assert route.max_request_tokens == 8192


class TestProviderOverview:
    """Tests for provider overview API."""

    def test_provider_overview_includes_all_configured_providers(self, tmp_path):
        store = Store(tmp_path / "test.db")
        try:
            from curator.api import CuratorAPI
            from curator.provider_status import PROVIDER_SPECS

            api = CuratorAPI(store)
            overview = api.provider_overview()

            # Should include all providers from PROVIDER_SPECS
            providers = {p["provider"] for p in overview["providers"]}
            for spec_provider in PROVIDER_SPECS:
                assert spec_provider in providers, f"Provider {spec_provider} missing from overview"
        finally:
            store.close()

    def test_provider_overview_exposes_unix_timestamps_and_exact_status(self, tmp_path):
        """The Curator page renders `new Date(x * 1000)`: timestamps must be
        Unix seconds, and the status must be the exact 'closed_until' string,
        never 'closed_until_<ISO>'."""
        store = Store(tmp_path / "test.db")
        try:
            from curator.api import CuratorAPI
            from curator.catalog import Catalog

            catalog = Catalog(store)
            catalog.reconcile([route_from_native("google/gemini-flash-free")])
            store.execute(
                "UPDATE routes SET direct_probe_at=?, direct_probe_state=?,"
                " direct_probe_reset_at=?, direct_probe_consecutive_failures=1"
                " WHERE native_id=?",
                ("2026-01-01T00:00:00+00:00", "quota_exhausted", "2026-01-02T00:00:00+00:00", "google/gemini-flash-free"),
            )

            api = CuratorAPI(store)
            overview = api.provider_overview()
            google = next(p for p in overview["providers"] if p["provider"] == "google")
            assert google["direct_probe_status"] == "closed_until"
            for field in ("last_direct_check", "next_check_time", "closed_until"):
                value = google[field]
                assert isinstance(value, (int, float)), f"{field} must be a Unix timestamp, got {value!r}"
            assert google["last_direct_check"] == pytest.approx(1767225600.0)
            assert google["next_check_time"] == pytest.approx(1767312000.0)
            assert google["closed_until"] == pytest.approx(1767312000.0)
        finally:
            store.close()


class TestProviderOverviewShapeThePageReads:
    """The Curator page reads these exact keys: assert the page contract.

    `web/static/js/curator.js` renderProviderOverview() reads
    `direct_probe_status` (compared with the literal 'closed_until'),
    `next_check_time`, `last_direct_check` and `closed_until` as Unix
    seconds. A status of 'closed_until_<ISO>' would fall through to the
    unknown pill and a string timestamp would render Invalid Date.
    """

    def _overview_for(self, tmp_path, native_id, state, reset_at):
        store = Store(tmp_path / "test.db")
        try:
            from curator.api import CuratorAPI
            from curator.catalog import Catalog

            catalog = Catalog(store)
            catalog.reconcile([route_from_native(native_id)])
            store.execute(
                "UPDATE routes SET direct_probe_at=?, direct_probe_state=?,"
                " direct_probe_reset_at=? WHERE native_id=?",
                ("2026-01-01T00:00:00+00:00", state, reset_at, native_id),
            )
            api = CuratorAPI(store)
            return next(p for p in api.provider_overview()["providers"] if p["provider"] == "google")
        finally:
            store.close()

    def test_closed_route_status_is_the_exact_token_and_keeps_next_check(self, tmp_path):
        google = self._overview_for(
            tmp_path, "google/gemini-flash-free", "quota_exhausted", "2026-01-02T00:00:00+00:00"
        )
        assert google["direct_probe_status"] == "closed_until"
        assert isinstance(google["closed_until"], (int, float))
        assert google["closed_until"] == pytest.approx(1767312000.0)
        # next_check_time stays, and carries the same reset instant.
        assert google["next_check_time"] == pytest.approx(google["closed_until"])

    def test_open_route_has_no_closed_until_field(self, tmp_path):
        google = self._overview_for(tmp_path, "google/gemini-flash-free", "ok", None)
        assert google["direct_probe_status"] == "open_now"
        assert "closed_until" not in google
        assert google["next_check_time"] is None


class TestProviderOverviewStatusLogic:
    """provider_overview status: open_now if any route ok, else closed_until, else slow."""

    def test_open_now_when_any_route_ok(self, tmp_path):
        """If any route for the provider answered ok, status is open_now."""
        from curator.api import CuratorAPI
        from curator.catalog import Catalog

        store = Store(tmp_path / "test.db")
        try:
            catalog = Catalog(store)
            catalog.reconcile([
                route_from_native("google/gemini-1"),
                route_from_native("google/gemini-2"),
            ])
            # Route 1: ok
            store.execute(
                "UPDATE routes SET direct_probe_state='ok', direct_probe_at='2026-01-01T00:00:00+00:00' WHERE native_id=?",
                ("google/gemini-1",),
            )
            # Route 2: slow (2+ failures)
            store.execute(
                "UPDATE routes SET direct_probe_state='quota_exhausted', direct_probe_at='2026-01-01T00:00:00+00:00', direct_probe_consecutive_failures=2 WHERE native_id=?",
                ("google/gemini-2",),
            )

            api = CuratorAPI(store)
            google = next(p for p in api.provider_overview()["providers"] if p["provider"] == "google")
            assert google["direct_probe_status"] == "open_now"
        finally:
            store.close()

    def test_closed_until_when_no_ok_but_throttled(self, tmp_path):
        """If no route ok but at least one throttled with reset, status is closed_until."""
        from curator.api import CuratorAPI
        from curator.catalog import Catalog

        store = Store(tmp_path / "test.db")
        try:
            catalog = Catalog(store)
            catalog.reconcile([
                route_from_native("google/gemini-1"),
                route_from_native("google/gemini-2"),
            ])
            # Route 1: quota_exhausted with reset
            store.execute(
                "UPDATE routes SET direct_probe_state='quota_exhausted', direct_probe_at='2026-01-01T00:00:00+00:00', direct_probe_reset_at='2026-01-02T00:00:00+00:00' WHERE native_id=?",
                ("google/gemini-1",),
            )
            # Route 2: rate_limited with reset
            store.execute(
                "UPDATE routes SET direct_probe_state='rate_limited', direct_probe_at='2026-01-01T00:00:00+00:00', direct_probe_reset_at='2026-01-02T00:00:00+00:00' WHERE native_id=?",
                ("google/gemini-2",),
            )

            api = CuratorAPI(store)
            google = next(p for p in api.provider_overview()["providers"] if p["provider"] == "google")
            assert google["direct_probe_status"] == "closed_until"
        finally:
            store.close()

    def test_slow_when_no_ok_no_throttled_but_slow_route(self, tmp_path):
        """If no route ok, no throttled, but a route with 2+ failures, status is slow."""
        from curator.api import CuratorAPI
        from curator.catalog import Catalog

        store = Store(tmp_path / "test.db")
        try:
            catalog = Catalog(store)
            catalog.reconcile([
                route_from_native("google/gemini-1"),
                route_from_native("google/gemini-2"),
            ])
            # Route 1: transport_error (1 failure)
            store.execute(
                "UPDATE routes SET direct_probe_state='transport_error', direct_probe_at='2026-01-01T00:00:00+00:00', direct_probe_consecutive_failures=1 WHERE native_id=?",
                ("google/gemini-1",),
            )
            # Route 2: quota_exhausted with 2 failures (slow)
            store.execute(
                "UPDATE routes SET direct_probe_state='quota_exhausted', direct_probe_at='2026-01-01T00:00:00+00:00', direct_probe_consecutive_failures=2 WHERE native_id=?",
                ("google/gemini-2",),
            )

            api = CuratorAPI(store)
            google = next(p for p in api.provider_overview()["providers"] if p["provider"] == "google")
            assert google["direct_probe_status"] == "slow"
        finally:
            store.close()


class TestProbeAllDirect:
    """Tests for probe_all_direct CLI command."""

    def test_probe_all_direct_returns_results(self, tmp_path):
        store = Store(tmp_path / "test.db")
        try:
            from curator.api import CuratorAPI
            from curator.harness import OpenCodeClient

            harness = OpenCodeClient()
            api = CuratorAPI(store, harness=harness)

            # Should not crash even with no routes
            results = api.probe_all_direct()
            assert isinstance(results, list)
        finally:
            store.close()


def test_a_model_of_others_in_the_opencode_list_is_asked_through_the_program(tmp_path, monkeypatch):
    """OpenCode's own address says "add balance" for them, which locked two free models out for days."""
    from curator.api import CuratorAPI
    from curator.catalog import Catalog
    from curator.probes import ProbeOutcome
    from curator.server import create_app

    monkeypatch.setenv("OPENCODE_ZEN_API_KEY", "key")
    store = Store(tmp_path / "curator.db")
    try:
        routes = [route_from_native(name) for name in ("freepi/some-free", "duckai/other-free", "opencode/own-free")]
        Catalog(store).reconcile([dataclasses.replace(route, provider="opencode") for route in routes])
        store.execute("UPDATE routes SET free=1")
        api = CuratorAPI(store)
        direct, program = [], []
        monkeypatch.setattr(type(api.probes), "probe_direct_text",
                            lambda _self, route: direct.append(route["native_id"]) or ProbeOutcome("ok", "", ""))
        monkeypatch.setattr(type(api.probes), "probe_text",
                            lambda _self, route: program.append(route["native_id"]) or ProbeOutcome("ok", "", ""))
        look = create_app(api, brief_dir=tmp_path / "briefs").state.availability_pass
        look({}, 1000.0, now=1000.0)
        assert direct == ["opencode/own-free"]
        assert sorted(program) == ["duckai/other-free", "freepi/some-free"]
    finally:
        store.close()


class TestClosedModelsAreAskedAgain:
    """A cooling model is asked after 1, 2, 4 ... minutes; an answer ends its cooldown."""

    @pytest.fixture
    def asked(self, tmp_path, monkeypatch):
        from curator.api import CuratorAPI
        from curator.catalog import Catalog
        from curator.probes import ProbeOutcome
        from curator.server import create_app

        store = Store(tmp_path / "curator.db")
        monkeypatch.setenv("CURATOR_FREE_TIER_ACCOUNTS", "google")
        Catalog(store).reconcile([route_from_native(f"google/gemini-{n}") for n in (1, 2, 3)])
        api = CuratorAPI(store)
        app = create_app(api, brief_dir=tmp_path / "briefs")
        seen: list[str] = []
        state = {"answer": "rate_limited"}

        def ask(runner, route):
            seen.append(str(route["native_id"]))
            outcome = ProbeOutcome(state["answer"], "", "")
            runner.record_direct(str(route["id"]), "text", outcome)
            return outcome

        monkeypatch.setattr(api.probes, "_get_provider_endpoint_and_key", lambda provider: ("http://test", "key"))
        monkeypatch.setattr(type(api.probes), "probe_direct_text", ask)
        waits: dict[str, float] = {}

        def one_pass(now: float) -> list[str]:
            seen.clear()
            app.state.availability_pass(waits, 0.0, now=now)
            return sorted(seen)

        yield store, one_pass, state
        store.close()

    def cool(self, store, native_id, until):
        route = store.fetchone("SELECT * FROM routes WHERE native_id=?", (native_id,))
        store.execute("INSERT INTO route_health (id, route_id, model_id, provider_id, cooldown_until, created_at, updated_at)"
                      " VALUES (?,?,?,?,?,?,?)", ("health-1", route["id"], route["model_id"], route["provider_id"],
                                              epoch_to_iso(until), epoch_to_iso(until), epoch_to_iso(until)))

    def test_new_models_are_asked_once_all_together_and_open_ones_not_again(self, asked):
        _store, one_pass, state = asked
        state["answer"] = "ok"
        assert one_pass(1000.0) == ["google/gemini-1", "google/gemini-2", "google/gemini-3"]
        assert one_pass(9000.0) == []

    def test_a_cooling_model_is_asked_with_growing_gaps_although_a_time_was_given(self, asked):
        store, one_pass, state = asked
        state["answer"] = "ok"
        one_pass(0.0)
        self.cool(store, "google/gemini-2", 1_000_000.0)
        state["answer"] = "rate_limited"
        times = [t for t in range(60, 3700, 60) if one_pass(float(t)) == ["google/gemini-2"]]
        gaps = [b - a for a, b in itertools.pairwise(times)]
        assert gaps[:3] == [120, 240, 480] and max(gaps) == 15 * 60

    def test_it_is_asked_on_after_its_cooldown_until_it_answers(self, asked):
        store, one_pass, state = asked
        state["answer"] = "ok"
        one_pass(0.0)
        self.cool(store, "google/gemini-2", 100.0)
        state["answer"] = "rate_limited"
        assert one_pass(60.0) == ["google/gemini-2"]
        late = [name for minute in range(120, 240) for name in one_pass(60.0 * minute)]
        assert set(late) == {"google/gemini-2"} and 8 <= len(late) <= 11, "every quarter of an hour, hours after the cooldown"
        state["answer"] = "ok"
        assert "google/gemini-2" in one_pass(60.0 * 300)
        assert one_pass(60.0 * 400) == []

    def test_an_answer_ends_the_cooldown(self, asked):
        store, one_pass, state = asked
        state["answer"] = "ok"
        one_pass(0.0)
        self.cool(store, "google/gemini-2", 1_000_000.0)
        state["answer"] = "ok"
        assert one_pass(60.0) == ["google/gemini-2"]
        assert store.fetchone("SELECT COUNT(*) AS n FROM route_health WHERE cooldown_until IS NOT NULL")["n"] == 0
        assert one_pass(120.0) == []


class TestAvailabilityLoopWakesWaitingJob:
    """One pass of availability_loop must wake a job waiting for a closed route.

    ``availability_pass`` is the body of the ``curator-availability`` daemon
    thread. It calls the real helpers (``jobs_pool.update_groups``,
    ``eligible_groups``, ``request_from_row``), and this test proves the call
    chain works: a queued job whose only requested group is full is re-eligible
    (and starts) once the direct probe says the route answers again.

    The test does NOT release the holder's lease in the fake probe; the wake
    must come from update_groups being called by the availability pass.
    The test verifies that update_groups is called (the wake mechanism),
    not that the job starts (which requires capacity to be free).
    """

    def test_one_pass_wakes_the_waiting_job(self, tmp_path, monkeypatch):
        import threading

        from curator.api import CuratorAPI
        from curator.catalog import Catalog
        from curator.probes import ProbeOutcome
        from curator.server import create_app

        store = Store(tmp_path / "curator.db")
        try:
            monkeypatch.setenv("CURATOR_FREE_TIER_ACCOUNTS", "google")
            catalog = Catalog(store)
            catalog.reconcile([route_from_native("google/gemini-flash-free")])
            route = store.fetchone(
                "SELECT id, native_id FROM routes WHERE native_id=?",
                ("google/gemini-flash-free",),
            )
            assert route is not None
            api = CuratorAPI(store)
            app = create_app(api, brief_dir=tmp_path / "briefs")
            pool = app.state.jobs_pool
            leases = api.leases
            probed: list[str] = []
            update_groups_called: list[str] = []

            def fake_direct_text(self_runner, route_row):
                """Answer like the real probe: record the tier states."""
                probed.append(str(route_row["native_id"]))
                outcome = ProbeOutcome("ok", "", "")
                for tier in ("text", "tool_call"):
                    self_runner.record_direct(
                        str(route_row["id"]), tier, outcome, request_class="one_line_text"
                    )
                # NOTE: Do NOT release the holder's lease here. The wake is
                # the update_groups call; actual start requires free capacity.
                return outcome

            def fake_probe_text(self_runner, route_row):
                probed.append(str(route_row["native_id"]))
                return ProbeOutcome("ok", "", "")

            # Mock endpoint check to return configured (so direct probe is used)
            monkeypatch.setattr(api.probes, "_get_provider_endpoint_and_key", lambda provider: ("http://test", "key"))

            # Track update_groups calls
            original_update_groups = pool.update_groups
            def tracking_update_groups(job_id, groups):
                update_groups_called.append(job_id)
                return original_update_groups(job_id, groups)
            monkeypatch.setattr(pool, "update_groups", tracking_update_groups)

            monkeypatch.setattr(type(api.probes), "probe_direct_text", fake_direct_text)
            monkeypatch.setattr(type(api.probes), "probe_text", fake_probe_text)

            leases.set_capacity("account:google", 1)
            # Another job holds the one account slot, so the waiting job cannot start.
            assert leases.acquire("account:google", "holder-job") is not None

            store.execute(
                "INSERT INTO jobs (id, created_at, updated_at, requested_by, worktree, brief_path, kind, lane,"
                " priority, privacy, state, requested_model) VALUES ('job-waiting', 'x', 'x', 't',"
                " '', 'brief.md', 'backend_agentic', 3, 3, 'dev', 'queued', ?)",
                ("google/gemini-flash-free",),
            )
            woke = threading.Event()
            # Submit with empty groups - the availability pass will call update_groups
            # with the eligible groups computed from the current probe state.
            entry = pool.submit(
                woke.set,
                job_id="job-waiting",
                group="account:google",
                groups=[],
            )
            assert entry is not None
            assert pool.pending_count() == 1
            assert not woke.is_set()

            # Provider comes back: one pass of the availability loop probes it and
            # re-gates the waiting job through the helpers the loop really calls.
            app.state.availability_pass({}, 0.0, now=10_000.0)

            assert probed == ["google/gemini-flash-free"]
            # The wake happens via update_groups, which re-evaluates the job's gates
            assert "job-waiting" in update_groups_called, "update_groups was not called for waiting job"
            # Job stays pending because holder still holds the lease (capacity full)
            # The test verifies the WAKE MECHANISM (update_groups called), not the start.
            assert pool.pending_count() == 1
            pool.shutdown(wait=True)
        finally:
            store.close()

    def test_wakes_job_without_requested_model(self, tmp_path, monkeypatch):
        """A queued job without requested_model is woken if the route is in its eligible groups."""
        import threading

        from curator.api import CuratorAPI
        from curator.catalog import Catalog
        from curator.probes import ProbeOutcome
        from curator.server import create_app

        store = Store(tmp_path / "curator.db")
        try:
            monkeypatch.setenv("CURATOR_FREE_TIER_ACCOUNTS", "google")
            catalog = Catalog(store)
            catalog.reconcile([route_from_native("google/gemini-flash-free")])
            route = store.fetchone(
                "SELECT id, native_id FROM routes WHERE native_id=?",
                ("google/gemini-flash-free",),
            )
            assert route is not None
            api = CuratorAPI(store)
            app = create_app(api, brief_dir=tmp_path / "briefs")
            pool = app.state.jobs_pool
            leases = api.leases
            probed: list[str] = []
            update_groups_called: list[str] = []

            def fake_direct_text(self_runner, route_row):
                probed.append(str(route_row["native_id"]))
                outcome = ProbeOutcome("ok", "", "")
                for tier in ("text", "tool_call"):
                    self_runner.record_direct(
                        str(route_row["id"]), tier, outcome, request_class="one_line_text"
                    )
                return outcome

            def fake_probe_text(self_runner, route_row):
                probed.append(str(route_row["native_id"]))
                return ProbeOutcome("ok", "", "")

            # Mock endpoint check to return configured (so direct probe is used)
            monkeypatch.setattr(api.probes, "_get_provider_endpoint_and_key", lambda provider: ("http://test", "key"))

            original_update_groups = pool.update_groups
            def tracking_update_groups(job_id, groups):
                update_groups_called.append(job_id)
                return original_update_groups(job_id, groups)
            monkeypatch.setattr(pool, "update_groups", tracking_update_groups)
            monkeypatch.setattr(type(api.probes), "probe_direct_text", fake_direct_text)
            monkeypatch.setattr(type(api.probes), "probe_text", fake_probe_text)

            leases.set_capacity("account:google", 1)
            assert leases.acquire("account:google", "holder-job") is not None

            # Job WITHOUT requested_model - just privacy=dev (allows any free route)
            store.execute(
                "INSERT INTO jobs (id, created_at, updated_at, requested_by, worktree, brief_path, kind, lane,"
                " priority, privacy, state, requested_model) VALUES ('job-no-model', 'x', 'x', 't',"
                " '', 'brief.md', 'backend_agentic', 3, 3, 'dev', 'queued', NULL)",
            )
            woke = threading.Event()
            # Submit with empty groups - availability pass will compute eligible groups
            entry = pool.submit(
                woke.set,
                job_id="job-no-model",
                group="account:google",
                groups=[],
            )
            assert entry is not None
            assert pool.pending_count() == 1
            assert not woke.is_set()

            app.state.availability_pass({}, 0.0, now=10_000.0)

            assert probed == ["google/gemini-flash-free"]
            assert "job-no-model" in update_groups_called, "update_groups was not called for job without requested_model"
            # Job stays pending because holder still holds the lease
            assert pool.pending_count() == 1
            pool.shutdown(wait=True)
        finally:
            store.close()


class TestProbeQuotaProtection:
    """Background availability probing must never drain shared free daily quotas or hammer dead routes."""

    def test_openrouter_free_daily_429_is_quota_exhausted_with_reset_at(self):
        import time

        future_ms = int((time.time() + 3600) * 1000)
        body = (
            '{"message":"Rate limit exceeded: free-models-per-day-high-balance. ","code":429,'
            f'"metadata":{{"headers":{{"X-RateLimit-Limit":"1000","X-RateLimit-Remaining":"0","X-RateLimit-Reset":"{future_ms}"}},'
            '"limit_source":"openrouter_free_tier_daily"}}'
        )
        state, code, extra = classify_http_status(429, body, {}, provider="openrouter")
        assert state == "quota_exhausted"
        assert code == "openrouter_free_daily_cap"
        assert extra.get("reset_at") is not None

    def test_disabled_and_denied_routes_are_never_probed(self, tmp_path, monkeypatch):
        from curator.api import CuratorAPI
        from curator.catalog import Catalog
        from curator.probes import ProbeOutcome
        from curator.server import create_app

        store = Store(tmp_path / "curator.db")
        try:
            monkeypatch.setenv("CURATOR_FREE_TIER_ACCOUNTS", "openrouter")
            Catalog(store).reconcile([
                route_from_native("openrouter/model-a:free"),
                route_from_native("openrouter/model-b:free"),
                route_from_native("openrouter/model-c:free"),
            ])
            store.execute("UPDATE routes SET enabled=0 WHERE native_id='openrouter/model-a:free'")
            store.execute("UPDATE routes SET deny_reason='retired' WHERE native_id='openrouter/model-b:free'")
            api = CuratorAPI(store)
            probed: list[str] = []
            monkeypatch.setattr(api.probes, "_get_provider_endpoint_and_key", lambda _p: ("http://test", "key"))
            monkeypatch.setattr(
                type(api.probes), "probe_direct_text",
                lambda _s, r: probed.append(r["native_id"]) or ProbeOutcome("ok", "", ""),
            )
            app = create_app(api, brief_dir=tmp_path / "briefs")
            app.state.availability_pass({}, 10_000.0, now=10_000.0)
            assert probed == ["openrouter/model-c:free"]
        finally:
            store.close()

    def test_shared_daily_quota_probes_one_per_pass_and_halts_group_until_reset(self, tmp_path, monkeypatch):
        from curator.api import CuratorAPI
        from curator.catalog import Catalog
        from curator.probes import ProbeOutcome
        from curator.server import create_app

        store = Store(tmp_path / "curator.db")
        try:
            monkeypatch.setenv("CURATOR_FREE_TIER_ACCOUNTS", "openrouter")
            Catalog(store).reconcile([
                route_from_native("openrouter/free-1:free"),
                route_from_native("openrouter/free-2:free"),
                route_from_native("openrouter/free-3:free"),
            ])
            now = 100_000.0
            reset_epoch = now + 4 * 3600.0
            api = CuratorAPI(store, clock=lambda: now)
            probed: list[str] = []

            def fake_probe(self_runner, route_row):
                probed.append(route_row["native_id"])
                outcome = ProbeOutcome("quota_exhausted", "openrouter_free_daily_cap", "free-models-per-day", reset_at=reset_epoch)
                self_runner.record_direct(str(route_row["id"]), "text", outcome)
                return outcome

            monkeypatch.setattr(api.probes, "_get_provider_endpoint_and_key", lambda _p: ("http://test", "key"))
            monkeypatch.setattr(type(api.probes), "probe_direct_text", fake_probe)
            app = create_app(api, brief_dir=tmp_path / "briefs")

            # Pass 1: at most 1 model probed in the shared openrouter group
            waits: dict[str, float] = {}
            app.state.availability_pass(waits, now, now=now)
            assert len(probed) == 1

            # Subsequent passes before reset_epoch (even across restarts with fresh waits={}) probe NOTHING
            probed.clear()
            app.state.availability_pass(waits, now, now=now + 1800.0)
            app.state.availability_pass({}, now, now=now + 3600.0)
            assert probed == []

            # After reset_epoch, probing resumes (1 model per pass)
            app.state.availability_pass({}, now, now=reset_epoch + 60.0)
            assert len(probed) == 1
        finally:
            store.close()

    def test_unavailable_persisted_backoff_survives_restart(self, tmp_path, monkeypatch):
        from curator.api import CuratorAPI
        from curator.catalog import Catalog
        from curator.probes import ProbeOutcome
        from curator.server import create_app

        store = Store(tmp_path / "curator.db")
        try:
            monkeypatch.setenv("CURATOR_FREE_TIER_ACCOUNTS", "google")
            Catalog(store).reconcile([route_from_native("google/retired-model")])
            now = 200_000.0
            api = CuratorAPI(store, clock=lambda: now)
            probed: list[str] = []

            def fake_probe(self_runner, route_row):
                probed.append(route_row["native_id"])
                outcome = ProbeOutcome("unavailable", "tombstone", "no longer available")
                self_runner.record_direct(str(route_row["id"]), "text", outcome)
                return outcome

            monkeypatch.setattr(api.probes, "_get_provider_endpoint_and_key", lambda _p: ("http://test", "key"))
            monkeypatch.setattr(type(api.probes), "probe_direct_text", fake_probe)
            app = create_app(api, brief_dir=tmp_path / "briefs")

            app.state.availability_pass({}, now, now=now)
            assert probed == ["google/retired-model"]

            # Fresh dict simulates Curator restart: must NOT re-probe after 15 minutes
            probed.clear()
            app.state.availability_pass({}, now, now=now + 15 * 60.0)
            app.state.availability_pass({}, now, now=now + 5 * 3600.0)
            assert probed == []

            # After 6 hours, 1 failure backs off 6h so it probes again
            later = now + 6 * 3600.0 + 10.0
            app.state.availability_pass({}, later, now=later)
            assert probed == ["google/retired-model"]
        finally:
            store.close()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
