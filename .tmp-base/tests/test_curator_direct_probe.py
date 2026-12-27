"""Tests for direct probe functionality with a fake HTTP server."""

from __future__ import annotations

import contextlib
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import ClassVar

import pytest

from curator.probes import ProbeRunner, classify_http_probe
from curator.store import Store
from tests.curator_fakes import seed_probe_ok, seed_route


class FakeHTTPHandler(BaseHTTPRequestHandler):
    """Fake HTTP server handler for testing direct probes."""

    response_data: ClassVar[dict] = {"status": 200, "body": '{"choices": [{"message": {"content": "OK"}}]}', "delay": 0}

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if self.response_data.get("delay"):
            time.sleep(self.response_data["delay"])
        self.send_response(self.response_data["status"])
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        # The client may have timed out before the answer.
        with contextlib.suppress(BrokenPipeError):
            self.wfile.write(self.response_data["body"].encode())


    def log_message(self, format, *args):
        pass  # Suppress logging


def _ensure_provider(store, provider_id):
    store.execute(
        "INSERT OR IGNORE INTO providers (id, adapter, account_group, privacy_class, config_version, created_at)"
        " VALUES (?, 'opencode_cli', ?, 'hosted', 1, ?)",
        (provider_id, f"account:{provider_id}", "2026-01-01T00:00:00+00:00"),
    )


@pytest.mark.live
class TestDirectProbeWithFakeServer:
    """Integration tests for direct probe using a fake HTTP server."""

    @pytest.fixture
    def store(self, tmp_path):
        store = Store(tmp_path / "test.db")
        yield store
        store.close()

    @pytest.fixture
    def route(self, store):
        from curator.catalog import route_from_native
        route = route_from_native("google/gemini-1.5-flash", free_tier=True, max_request_tokens=8192)
        seed_route(store, route.route_id, provider_id="google", native_id=route.native_id, free=1, free_tier=1, max_request_tokens=8192)
        seed_probe_ok(store, route.route_id)
        return store.fetchone("SELECT * FROM routes WHERE id=?", (route.route_id,))

    def _make_fake_server(self):
        """Create and start a fake HTTP server (threading, daemon handlers)."""
        server = ThreadingHTTPServer(("127.0.0.1", 0), FakeHTTPHandler)
        server.daemon_threads = True
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        # Wait for server to be ready
        for _ in range(50):
            try:
                req = urllib.request.Request(f"http://127.0.0.1:{port}/chat/completions", data=b"{}", method="POST")
                urllib.request.urlopen(req, timeout=0.2)
                break
            except Exception:
                time.sleep(0.02)
        return server, thread, f"http://127.0.0.1:{port}"

    def test_direct_probe_success(self, store, route, monkeypatch):
        server, thread, fake_server = self._make_fake_server()
        try:
            FakeHTTPHandler.response_data = {
                "status": 200,
                "body": '{"choices": [{"message": {"content": "OK"}}]}',
            }
            monkeypatch.setenv("GEMINI_BASE_URL", fake_server)
            monkeypatch.setenv("GEMINI_API_KEY", "test-key")
            runner = ProbeRunner(store)
            outcome = runner.probe_direct_text(route)
            assert outcome.state == "ok"
            assert outcome.answered is True
            assert outcome.latency_ms >= 0
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_direct_probe_freepi_daily_cap(self, store, route, monkeypatch):
        server, thread, fake_server = self._make_fake_server()
        try:
            FakeHTTPHandler.response_data = {
                "status": 429,
                "body": '{"error": {"message": "daily_cap exceeded, resets at UTC midnight"}}',
            }
            _ensure_provider(store, "freepi")
            route["provider_id"] = "freepi"
            store.execute("UPDATE routes SET provider_id='freepi' WHERE id=?", (route["id"],))
            monkeypatch.setenv("FREEPI_BASE_URL", fake_server)
            monkeypatch.setenv("FREEPI_API_KEY", "test-key")
            runner = ProbeRunner(store)
            outcome = runner.probe_direct_text(route)
            assert outcome.state == "quota_exhausted"
            assert outcome.error_code == "freepi_daily_cap"
            assert outcome.reset_at is not None
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_direct_probe_duckai_cooldown(self, store, route, monkeypatch):
        server, thread, fake_server = self._make_fake_server()
        try:
            FakeHTTPHandler.response_data = {
                "status": 429,
                "body": '{"error": {"message": "cooling down or daily cap reached"}}',
            }
            _ensure_provider(store, "duckai")
            route["provider_id"] = "duckai"
            store.execute("UPDATE routes SET provider_id='duckai' WHERE id=?", (route["id"],))
            monkeypatch.setenv("DUCKAI_BASE_URL", fake_server)
            monkeypatch.setenv("DUCKAI_API_KEY", "test-key")
            runner = ProbeRunner(store)
            outcome = runner.probe_direct_text(route)
            assert outcome.state == "rate_limited"
            assert outcome.error_code == "duckai_cooldown"
            assert outcome.reset_at is not None
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_direct_probe_google_per_model_quota(self, store, route, monkeypatch):
        server, thread, fake_server = self._make_fake_server()
        try:
            FakeHTTPHandler.response_data = {
                "status": 429,
                "body": '{"error": {"message": "retry in 9h51m"}}',
            }
            monkeypatch.setenv("GEMINI_BASE_URL", fake_server)
            monkeypatch.setenv("GEMINI_API_KEY", "test-key")
            runner = ProbeRunner(store)
            outcome = runner.probe_direct_text(route)
            assert outcome.state == "quota_exhausted"
            assert outcome.error_code == "google_per_model_quota"
            assert outcome.reset_at is not None
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_direct_probe_google_high_demand(self, store, route, monkeypatch):
        server, thread, fake_server = self._make_fake_server()
        try:
            FakeHTTPHandler.response_data = {
                "status": 503,
                "body": '{"error": {"message": "high demand, please retry later"}}',
            }
            monkeypatch.setenv("GEMINI_BASE_URL", fake_server)
            monkeypatch.setenv("GEMINI_API_KEY", "test-key")
            runner = ProbeRunner(store)
            outcome = runner.probe_direct_text(route)
            assert outcome.state == "capacity_limited"
            assert outcome.error_code == "google_high_demand"
            assert outcome.reset_at is not None
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_direct_probe_groq_request_too_large(self, store, route, monkeypatch):
        server, thread, fake_server = self._make_fake_server()
        try:
            FakeHTTPHandler.response_data = {
                "status": 413,
                "body": '{"error": {"message": "Limit 7000, Requested 10544"}}',
            }
            _ensure_provider(store, "groq")
            route["provider_id"] = "groq"
            store.execute("UPDATE routes SET provider_id='groq' WHERE id=?", (route["id"],))
            monkeypatch.setenv("GROQ_BASE_URL", fake_server)
            monkeypatch.setenv("GROQ_API_KEY", "test-key")
            runner = ProbeRunner(store)
            outcome = runner.probe_direct_text(route)
            assert outcome.state == "too_large"
            assert outcome.error_code == "request_too_large"
            extra = getattr(outcome, "extra", {})
            assert extra.get("max_request_tokens") == 7000
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_direct_probe_model_not_found(self, store, route, monkeypatch):
        server, thread, fake_server = self._make_fake_server()
        try:
            FakeHTTPHandler.response_data = {
                "status": 404,
                "body": '{"error": {"message": "model no longer available"}}',
            }
            monkeypatch.setenv("GEMINI_BASE_URL", fake_server)
            monkeypatch.setenv("GEMINI_API_KEY", "test-key")
            runner = ProbeRunner(store)
            outcome = runner.probe_direct_text(route)
            assert outcome.state == "unavailable"
            assert outcome.error_code == "tombstone"
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_direct_probe_billing_required(self, store, route, monkeypatch):
        server, thread, fake_server = self._make_fake_server()
        try:
            FakeHTTPHandler.response_data = {
                "status": 402,
                "body": '{"error": {"message": "billing is required for this model"}}',
            }
            monkeypatch.setenv("GEMINI_BASE_URL", fake_server)
            monkeypatch.setenv("GEMINI_API_KEY", "test-key")
            runner = ProbeRunner(store)
            outcome = runner.probe_direct_text(route)
            assert outcome.state == "paid_only"
            assert outcome.error_code == "billing_required"
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_direct_probe_connection_error(self, store, route, monkeypatch):
        monkeypatch.setenv("GEMINI_BASE_URL", "http://127.0.0.1:9999")
        monkeypatch.setenv("GEMINI_API_KEY", "test-key")
        runner = ProbeRunner(store)
        outcome = runner.probe_direct_text(route)
        assert outcome.state == "probe_failed"
        assert outcome.error_code == "transport_error"

    def test_direct_probe_timeout(self, store, route, monkeypatch):
        server, thread, fake_server = self._make_fake_server()
        try:
            FakeHTTPHandler.response_data = {
                "status": 200,
                "body": '{"choices": [{"message": {"content": "OK"}}]}',
                "delay": 1.0,
            }
            monkeypatch.setattr("curator.probes.DIRECT_PROBE_TIMEOUT_S", 0.3)
            monkeypatch.setenv("GEMINI_BASE_URL", fake_server)
            monkeypatch.setenv("GEMINI_API_KEY", "test-key")
            runner = ProbeRunner(store)
            outcome = runner.probe_direct_text(route)
            assert outcome.state == "probe_failed"
            assert outcome.error_code == "transport_error"
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_probe_failed_does_not_demote_route(self, store, route, monkeypatch):
        monkeypatch.setenv("GEMINI_BASE_URL", "http://127.0.0.1:9999")
        monkeypatch.setenv("GEMINI_API_KEY", "test-key")
        runner = ProbeRunner(store)
        outcome = runner.probe_direct_text(route)
        assert outcome.state == "probe_failed"
        updated_route = store.fetchone("SELECT * FROM routes WHERE id=?", (route["id"],))
        assert updated_route["direct_probe_state"] == "probe_failed"
        assert updated_route["direct_probe_consecutive_failures"] == 0

    def test_direct_probe_ok_resets_failures(self, store, route, monkeypatch):
        store.execute(
            "UPDATE routes SET direct_probe_consecutive_failures=3 WHERE id=?",
            (route["id"],),
        )
        server, thread, fake_server = self._make_fake_server()
        try:
            FakeHTTPHandler.response_data = {
                "status": 200,
                "body": '{"choices": [{"message": {"content": "OK"}}]}',
            }
            monkeypatch.setenv("GEMINI_BASE_URL", fake_server)
            monkeypatch.setenv("GEMINI_API_KEY", "test-key")
            runner = ProbeRunner(store)
            outcome = runner.probe_direct_text(route)
            assert outcome.state == "ok"
            updated_route = store.fetchone("SELECT * FROM routes WHERE id=?", (route["id"],))
            assert updated_route["direct_probe_consecutive_failures"] == 0
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


class TestClassifyHttpProbe:
    """Tests for classify_http_probe function."""

    def test_classify_http_probe_success(self):
        outcome = classify_http_probe(200, '{"choices": [{"message": {"content": "OK"}}]}', {}, tier="text", provider="google")
        assert outcome.state == "ok"
        assert outcome.answered is True

    def test_classify_http_probe_freepi_daily_cap(self):
        body = '{"error": {"message": "daily_cap exceeded, resets at UTC midnight"}}'
        outcome = classify_http_probe(429, body, {}, tier="text", provider="freepi")
        assert outcome.state == "quota_exhausted"
        assert outcome.error_code == "freepi_daily_cap"
        assert outcome.extra.get("reset_at") is not None

    def test_classify_http_probe_duckai_cooldown(self):
        body = '{"error": {"message": "cooling down or daily cap reached"}}'
        outcome = classify_http_probe(429, body, {}, tier="text", provider="duckai")
        assert outcome.state == "rate_limited"
        assert outcome.error_code == "duckai_cooldown"
        assert outcome.extra.get("reset_at") is not None

    def test_classify_http_probe_google_quota(self):
        body = '{"error": {"message": "retry in 9h51m"}}'
        outcome = classify_http_probe(429, body, {}, tier="text", provider="google")
        assert outcome.state == "quota_exhausted"
        assert outcome.error_code == "google_per_model_quota"
        assert outcome.extra.get("reset_at") is not None

    def test_classify_http_probe_groq_too_large(self):
        body = '{"error": {"message": "Limit 7000, Requested 10544"}}'
        outcome = classify_http_probe(413, body, {}, tier="text", provider="groq")
        assert outcome.state == "too_large"
        assert outcome.error_code == "request_too_large"
        assert outcome.extra.get("max_request_tokens") == 7000

    def test_classify_http_probe_tombstone(self):
        body = '{"error": {"message": "model no longer available"}}'
        outcome = classify_http_probe(404, body, {}, tier="text", provider="openrouter")
        assert outcome.state == "unavailable"
        assert outcome.error_code == "tombstone"

    def test_classify_http_probe_billing_required(self):
        body = '{"error": {"message": "billing is required for this model"}}'
        outcome = classify_http_probe(402, body, {}, tier="text", provider="google")
        assert outcome.state == "paid_only"
        assert outcome.error_code == "billing_required"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
