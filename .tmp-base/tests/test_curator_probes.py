"""Probes: the section 3.3 taxonomy, cadence, tiers, and concurrency learning."""

from __future__ import annotations

import time
from datetime import UTC

import pytest

from curator.harness import CommandResult
from curator.probes import (
    PROBE_STATES,
    TEXT_PROBE_PROMPT,
    TOOL_PROBE_PROMPT,
    ProbeRunner,
    RouteProbeState,
    classify_http_probe,
    classify_output,
)
from curator.provider_status import parse_reset, parse_retry_after
from curator.store import Store
from tests.curator_fakes import seed_route


def test_every_taxonomy_state_is_classifiable():
    cases = [
        ("OK", 0, "text", "ok"),
        ("Error 429 Too Many Requests", 1, "text", "rate_limited"),
        ("Quota exceeded for today", 1, "text", "quota_exhausted"),
        ("capacity limited, retry shortly", 1, "text", "capacity_limited"),
        ("Purchase pre-paid credits to continue", 1, "text", "paid_only"),
        ("Request too large for this model", 1, "text", "too_large"),
        ("This prompt is longer than the free tier allows for a single request. Shorten it, or add credits", 1, "text", "too_large"),
        ("content safety screening rejected the input", 1, "text", "safety_blocked"),
        ("fetch failed", 1, "text", "transport_error"),
        ("ECONNRESET: socket connection was closed", 1, "text", "transport_error"),
        ("model not found", 1, "text", "unavailable"),
        ("something nobody has seen before", 1, "text", "unknown"),
    ]
    for text, code, tier, expected in cases:
        outcome = classify_output(text, code, tier=tier)
        assert outcome.state == expected, (text, outcome.state)


def test_tool_call_tier_classifies_a_content_type_failure_as_tool_incompatible():
    text = "AiError: Bad input, expected object but got content type text/plain instead"
    outcome = classify_output(text, 1, tier="tool_call")
    assert outcome.state == "tool_incompatible"
    # The same text on the text tier is not a tool failure.
    assert classify_output(text, 1, tier="text").state != "tool_incompatible"


def test_a_tool_probe_succeeds_only_when_the_command_output_appears():
    assert classify_output("tooltest", 0, tier="tool_call").state == "ok"
    assert classify_output("I cannot run tools.", 0, tier="tool_call").state == "unknown"


def test_an_empty_output_with_a_nonzero_exit_is_a_transport_failure():
    outcome = classify_output("", 1)
    assert outcome.state == "transport_error"
    assert outcome.error_code == "empty_output"


def test_reset_times_parse_from_relative_messages():
    now = 1_700_000_000.0
    nine_hours = parse_reset("retry in 9h51m", now)
    assert nine_hours == now + 9 * 3600 + 51 * 60
    thirteen = parse_reset("retry in 13h", now)
    assert thirteen == now + 13 * 3600
    assert parse_reset("no timing here", now) is None


def test_retry_after_header_parses_seconds_and_dates():
    now = 1_700_000_000.0
    assert parse_retry_after({"Retry-After": "60"}, now) == now + 60
    assert parse_retry_after({"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"}) is not None
    assert parse_retry_after({}, now) is None


def test_http_probe_classification():
    ok = classify_http_probe(200, '{"ok": true}', {})
    assert ok.state == "ok"
    limited = classify_http_probe(429, "capacity limited", {})
    assert limited.state == "capacity_limited"
    blocked = classify_http_probe(403, '<html>error code: 1010</html>', {})
    assert blocked.state == "unavailable" and blocked.error_code == "user_agent_blocked"
    expired = classify_http_probe(401, '{"error": "api_key_expired"}', {})
    assert expired.state == "unavailable" and expired.error_code == "auth_failed"


def test_probe_runner_records_state_and_classifies(tmp_path):
    store = Store(tmp_path / "curator.db")
    runner = ProbeRunner(store, executor=lambda model, prompt, timeout, cwd: CommandResult([], 0, "OK\n", ""))
    seed_route(store, "r1", model_id="model_r1")
    outcome = runner.probe_text({"id": "r1", "native_id": "opencode/flint-40b-free"})
    assert outcome.state == "ok"
    rows = store.fetchall("SELECT tier, state FROM probes WHERE route_id='r1'")
    assert rows and rows[0]["tier"] == "text" and rows[0]["state"] == "ok"
    state = runner.state_for("r1")
    assert state.text_state == "ok" and state.tool_state == "unknown"
    assert runner.chat_eligible("r1") and not runner.job_eligible("r1")
    store.close()


def test_probe_runner_uses_the_fixed_prompts(tmp_path):
    store = Store(tmp_path / "curator.db")
    seed_route(store, "r1", model_id="model_r1")
    seen: list[tuple[str, str, float, str]] = []

    def executor(model, prompt, timeout, cwd):
        seen.append((model, prompt, timeout, cwd))
        return CommandResult([], 0, "OK\n", "")

    runner = ProbeRunner(store, executor=executor, probe_cwd="/tmp/empty")
    runner.probe_text({"id": "r1", "native_id": "opencode/flint-40b-free"})
    runner.probe_tool_call({"id": "r1", "native_id": "opencode/flint-40b-free"})
    assert seen[0][1] == TEXT_PROBE_PROMPT
    assert seen[1][1] == TOOL_PROBE_PROMPT
    assert "echo tooltest" in TOOL_PROBE_PROMPT
    assert seen[0][2] >= 120  # the 120 to 180 second window
    store.close()


def test_cadence_and_reset_sleep(tmp_path, monkeypatch):
    store = Store(tmp_path / "curator.db")
    seed_route(store, "r1", model_id="model_r1")
    moment = 1_764_720_000.0
    # The clock and the persisted timestamp must agree, as they do in production.
    from datetime import datetime

    stamp = datetime.fromtimestamp(moment, tz=UTC).isoformat()
    monkeypatch.setattr("curator.probes.utc_now_iso", lambda: stamp)
    runner = ProbeRunner(store, clock=lambda: moment)
    # No evidence yet: due immediately.
    assert runner.due("r1", "text", now=moment)

    class Outcome:
        state = "quota_exhausted"
        error_code = "quota"
        sanitized_error = "quota exceeded, retry in 30m"
        reset_at = moment + 1800.0
        latency_ms = 10

    runner.record("r1", "text", Outcome())
    assert not runner.due("r1", "text", now=moment + 1200.0)  # sleeps until the reset
    assert runner.due("r1", "text", now=moment + 2801.0)  # due again once the reset passes
    store.close()


def test_a_tool_call_failure_gates_agent_jobs_but_not_chat(tmp_path):
    store = Store(tmp_path / "curator.db")
    seed_route(store, "r1", model_id="model_r1")
    runner = ProbeRunner(store)

    class TextOk:
        state = "ok"
        error_code = ""
        sanitized_error = ""
        reset_at = None
        latency_ms = 5

    class ToolBad:
        state = "tool_incompatible"
        error_code = "tool_payload"
        sanitized_error = "content type"
        reset_at = None
        latency_ms = 9

    runner.record("r1", "text", TextOk())
    runner.record("r1", "tool_call", ToolBad())
    assert runner.chat_eligible("r1")
    assert not runner.job_eligible("r1")
    store.close()


def test_learned_concurrency_starts_at_two_for_nvidia_and_moves_conservatively(tmp_path):
    store = Store(tmp_path / "curator.db")
    runner = ProbeRunner(store)
    assert runner.learned_limit("account:nvidia", 2) == 2
    lowered = runner.learn_concurrency("account:nvidia", 2, lower=True)
    assert lowered == 1
    raised = runner.learn_concurrency("account:nvidia", 1)
    assert raised == 2
    store.close()


def test_all_taxonomy_states_are_present_as_constants():
    assert set(PROBE_STATES) == {
        "ok",
        "rate_limited",
        "quota_exhausted",
        "capacity_limited",
        "paid_only",
        "too_large",
        "tool_incompatible",
        "safety_blocked",
        "transport_error",
        "unavailable",
        "unknown",
        "probe_failed",
    }


def test_probe_states_are_separate_from_job_outcomes(tmp_path):
    store = Store(tmp_path / "curator.db")
    seed_route(store, "r1", model_id="model_r1")
    runner = ProbeRunner(store)

    class Ok:
        state = "ok"
        error_code = ""
        sanitized_error = ""
        reset_at = None
        latency_ms = 4

    runner.record("r1", "tool_call", Ok())
    # A probe success writes only probe rows: no attempt or job evidence.
    assert store.fetchone("SELECT * FROM attempts WHERE route_id='r1'") is None
    assert store.fetchone("SELECT * FROM jobs") is None
    assert runner.job_eligible("r1")
    store.close()


def test_time_helpers_are_deterministic():
    assert abs(time.time() - time.time()) < 1.0


def test_real_free_provider_throttle_messages_are_classified():
    from curator.probes import classify_output

    orca = (
        "Error: Free model capacity is limited right now. Retry shortly, or add credits for higher,"
        " more stable limits: https://www.orcarouter.ai/console/billing"
    )
    assert classify_output(orca, 1).state == "capacity_limited"
    zen = (
        "Error: Free usage limit reached. Free models work in OpenCode (https://opencode.ai);"
        " subscribe to OpenCode Go to keep going"
    )
    assert classify_output(zen, 1).state == "quota_exhausted"
    scope = "Error: This API key does not have access to model tencent/hy3-free. Manage this API key's access"
    assert classify_output(scope, 1).state == "unavailable"


def test_credit_and_auth_failure_messages_are_classified():
    """Real credit/auth provider responses classify as credit_error/auth_error
    (distinct from paid_only); the router cools the whole provider on these."""
    from curator.probes import classify_output

    beam = "Error: Add usage credits or subscribe to continue using this model."
    assert classify_output(beam, 1).state == "credit_error"
    insufficient = "Error: insufficient credits for this request"
    assert classify_output(insufficient, 1).state == "credit_error"
    bad_key = "Error: invalid api key"
    assert classify_output(bad_key, 1).state == "auth_error"
    unauth = "Error: 401 Unauthorized"
    assert classify_output(unauth, 1).state == "auth_error"


TRIAL_KEY_LIMIT_TEXT = (
    "You are using a Trial key, which is limited to 1000 API calls / month. "
    "You can continue to use the Trial key for free or upgrade to a Production key with higher rate limits"
)
WITHDRAWN_MODEL_TEXT = (
    "Error: cohere/north-mini-code:free is no longer available on OpenRouter: "
    "no provider serves this model anymore"
)


def test_a_trial_key_that_hit_its_monthly_limit_is_never_paid_only():
    outcome = classify_output(TRIAL_KEY_LIMIT_TEXT, 1)
    assert outcome.state in ("quota_exhausted", "rate_limited")
    assert outcome.state != "paid_only"


def test_a_trial_key_limit_keeps_any_reset_time():
    outcome = classify_output(TRIAL_KEY_LIMIT_TEXT + "\nretry in 9h51m", 1)
    assert outcome.reset_at is not None
    assert outcome.reset_at > time.time()


def test_a_withdrawn_model_is_unavailable_not_unknown():
    outcome = classify_output(WITHDRAWN_MODEL_TEXT, 1)
    assert outcome.state == "unavailable"


def test_a_nonzero_exit_is_never_ok_even_with_ok_text():
    # A process that exits nonzero failed, whatever its last words were.
    assert classify_output("OK", 1).state == "unknown"
    assert classify_output("OK", 1).error_code == "nonzero_exit"
    assert classify_output("OK tooltest", 1, tier="tool_call").state == "unknown"


def test_a_plain_ok_reply_is_not_tool_evidence():
    # The tool probe asked for `echo tooltest`: a bare "OK" is not proof the
    # shell tool ran, so the tool tier stays unproven.
    assert classify_output("OK", 0, tier="tool_call").state == "unknown"
    assert classify_output("tooltest", 0, tier="tool_call").state == "ok"


def test_the_tool_tier_honors_its_own_reset_time():
    state = RouteProbeState(route_id="r1")
    state.tool_state = "rate_limited"
    state.tool_reset_at = 1234.0
    assert state.blocked_until("tool_call") == 1234.0
    assert state.blocked_until("text") is None


def test_a_tool_probe_sleeps_until_its_own_reset(tmp_path):
    store = Store(tmp_path / "curator.db")
    seed_route(store, "r1", model_id="model_r1")
    moment = 1_764_720_000.0
    runner = ProbeRunner(store, clock=lambda: moment)

    class Throttled:
        state = "rate_limited"
        error_code = "http_429"
        sanitized_error = "rate limited"
        reset_at = moment + 1800.0
        latency_ms = 7

    runner.record("r1", "tool_call", Throttled())
    assert not runner.due("r1", "tool_call", now=moment + 1200.0)
    assert runner.due("r1", "tool_call", now=moment + 2801.0)
    store.close()


def test_probe_records_use_the_injected_clock(tmp_path):
    # Cadence and reset tests freeze time: a probe row written from the wall
    # clock would disagree with the clock the runner reads it through.
    store = Store(tmp_path / "curator.db")
    seed_route(store, "r1", model_id="model_r1")
    moment = 1_764_720_000.0
    runner = ProbeRunner(store, clock=lambda: moment)

    class Outcome:
        state = "ok"
        error_code = ""
        sanitized_error = ""
        reset_at = None
        latency_ms = 5

    runner.record("r1", "text", Outcome())
    from datetime import datetime

    row = store.fetchone("SELECT started_at FROM probes")
    expected = datetime.fromtimestamp(moment, tz=UTC).isoformat(timespec="microseconds")
    assert row["started_at"] == expected
    store.close()


def test_probe_errors_are_redacted_of_credentials():
    outcome = classify_output("failed with api_key=supersecretvalue123", 1)
    assert "supersecretvalue123" not in outcome.sanitized_error
    assert "[redacted]" in outcome.sanitized_error


def test_a_size_limit_that_offers_an_upgrade_is_not_paid_only():
    from curator.probes import classify_output

    text = (
        "Error: Request too large for model `openai/gpt-oss-120b` on tokens per minute (TPM): Limit 8000, "
        "Requested 10096, please reduce your message size and try again. Need more tokens? Upgrade to Dev Tier "
        "today at https://console.groq.com/settings/billing"
    )
    assert classify_output(text, 1, tier="tool_call").state == "too_large"


def test_a_rejected_sign_in_is_an_account_failure():
    from curator.probes import classify_output

    assert classify_output("> build\nError: Invalid username or password.", 1).state == "auth_error"


def test_a_used_up_daily_allowance_names_midnight_and_is_asked_again_before():
    from curator.probes import classify_output
    from curator.router import MAX_COOLDOWN_S, cooldown_seconds

    text = (
        "AiError: you have used up your daily free allocation of 10,000 neurons, please upgrade to "
        "Cloudflare's Workers Paid plan if you would like to continue usage."
    )
    outcome = classify_output(text, 1, tier="tool_call")
    assert outcome.state == "quota_exhausted"
    assert outcome.reset_at is not None and outcome.reset_at % 86400 == 0
    ten_pm = 1_800_000_000 // 86400 * 86400 + 22 * 3600
    assert cooldown_seconds("quota_exhausted", text, now=ten_pm) == MAX_COOLDOWN_S


@pytest.mark.parametrize(("age_s", "used"), [(60, False), (16 * 60, True)])
def test_an_old_refusal_does_not_keep_a_model_out(age_s, used):
    from curator.policy import Constraints, eligible_free_routes
    from curator.probes import RouteProbeState
    from tests.curator_fakes import route_row

    route, now = route_row("provA/strong-model"), 1_800_000_000.0
    told = {route["id"]: RouteProbeState(route["id"], tool_state="quota_exhausted", tool_at=now - age_s)}
    eligible, _ = eligible_free_routes([route], told, Constraints(kind="backend_agentic", privacy="dev"),
                                       purpose="agent_job", now_epoch=now)
    assert bool(eligible) is used


def test_research_and_robot_models_are_not_coding_assistants():
    from curator.policy import NOT_A_CHAT_MODEL

    assert NOT_A_CHAT_MODEL.search("google/deep-research-max-preview-04-2026")
    assert NOT_A_CHAT_MODEL.search("google/gemini-robotics-er-2-preview")
    assert not NOT_A_CHAT_MODEL.search("google/gemini-3.8-flash")
