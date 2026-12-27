"""Scheduled synthetic probes, error classification, and learned concurrency.

Three tiers, each admitting a route to a different use:

1. A text probe proves only that the route answers a tiny request. It is enough
   for health views, not enough to schedule agent work.
2. A tool-call probe runs a fixed synthetic instruction (``echo tooltest``
   through the harness shell tool). Agent jobs require this tier.
3. Long-job evidence comes only from real sanitized job outcomes; a probe never
   confers it, and probe state and job outcome state stay separate fields.

Direct probes (section 2 of brief) go straight to the provider's OpenAI-compatible
endpoint, with a 20s timeout, small max_tokens, at most 8 at once. Local failures
(client start, connection reset, our own timeout under load) are "probe_failed"
and must NOT cool or demote a route.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .harness import STRIP_ANSI, CommandResult, HarnessClient
from .provider_status import classify_http_status, parse_reset, parse_retry_after, redact
from .store import Store, epoch_to_iso, new_id, utc_now_iso

PROBE_VERSION = 1
TEXT_PROBE_TIMEOUT_S = 150.0  # the 120 to 180 second window from section 3.2
TOOL_PROBE_TIMEOUT_S = 240.0
TEXT_CADENCE_S = 900  # 15 minutes between text probes of an active free route
IDLE_CADENCE_S = 6 * 3600
RECHECK_AFTER_RESET_S = 60
# A model that failed for a passing reason is excluded from every job until a
# probe says otherwise, so it is looked at again long before IDLE_CADENCE_S.
RECOVERY_CADENCE_S = 900
RECOVERY_CADENCE_WAITING_S = 300  # while a job is queued
RECOVERABLE_STATES = frozenset({
    "quota_exhausted", "capacity_limited", "rate_limited", "credit_error", "transport_error",
})

# Direct probe settings (section 2 of brief)
DIRECT_PROBE_TIMEOUT_S = 20.0
DIRECT_PROBE_MAX_TOKENS = 16
DIRECT_PROBE_MAX_CONCURRENT = 8
# No refusal keeps a model out for longer, whatever its reason: then it is asked again.
PAID_ONLY_AGAIN_S = 15 * 60.0

TEXT_PROBE_PROMPT = "Reply with just the word OK."
TOOL_PROBE_PROMPT = (
    "Use your shell tool to run exactly `echo tooltest`, then reply with the command output only."
)

# Section 3.3 taxonomy, in probe-state order.
PROBE_STATES = (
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
    "probe_failed",  # local failure (client start, connection reset, our timeout under load) - does NOT demote
)

TERMINAL_FOR_REQUEST = frozenset(
    {"quota_exhausted", "capacity_limited", "safety_blocked", "unavailable", "paid_only", "too_large"}
)

TRANSPORT_PATTERNS = re.compile(
    r"ECONNRESET|ETIMEDOUT|ECONNREFUSED|socket connection was closed|fetch failed|network error|connection (?:dropped|reset|refused)",
    re.IGNORECASE,
)
QUOTA_PATTERNS = re.compile(
    r"usage limit|insufficient balance|free (?:usage )?limit|quota|exceeded your|daily limit|daily cap|free-models-per-day|"
    r"retry in \d|429|too many requests|rate limit",
    re.IGNORECASE,
)
CAPACITY_PATTERNS = re.compile(
    r"capacity limited|capacity is limited|retry shortly|overloaded|high demand|"
    r"stream ended without finish_reason|503|502",
    re.IGNORECASE,
)
SAFETY_PATTERNS = re.compile(r"content safety|safety screening|content filter|safety system|flagged", re.IGNORECASE)
PAID_PATTERNS = re.compile(
    r"purchase pre-?paid credits|not available in your subscription|not available on the workers free|paid plan|"
    r"requires a paid|upgrade",
    re.IGNORECASE,
)
DAILY_ALLOWANCE_PATTERNS = re.compile(r"used up your daily free allocation", re.IGNORECASE)
#: A free limit with a stated end ("20 requests per day on Free Tier, retry in
#: 8h21m"). The offer to upgrade behind it does not make the model a paid one.
TIMED_LIMIT_PATTERNS = re.compile(r"rate limit|too many requests|requests per (?:second|minute|hour|day)", re.IGNORECASE)
#: "limit: 16000 input tokens per minute on Free Tier": there is a free share, whatever is offered after it.
FREE_SHARE_PATTERNS = re.compile(r"\blimit:\s*[1-9][\d,.]*[^\n]{0,60}\bfree tier", re.IGNORECASE)
TRIAL_KEY_PATTERNS = re.compile(r"trial key", re.IGNORECASE)
TRIAL_LIMIT_PATTERNS = re.compile(
    r"api calls / month|monthly limit|limited to \d+ API calls", re.IGNORECASE
)
TRIAL_QUOTA_KEYWORDS = re.compile(r"quota|usage limit|free (?:usage )?limit|exceeded", re.IGNORECASE)
CREDIT_PATTERNS = re.compile(
    r"add usage credits or subscribe|insufficient credits|purchase credits|out of credits|credit balance is|"
    r"need credits to|upgrade to use|payment required|billing error|no credits available",
    re.IGNORECASE,
)
AUTH_PATTERNS = re.compile(
    r"invalid api key|invalid username or password|authentication failed|unauthorized|invalid token|"
    r"api key (?:invalid|missing|expired)|access denied|forbidden|401|403",
    re.IGNORECASE,
)
TOO_LARGE_PATTERNS = re.compile(
    r"request too large|too large for|longer than the maximum|maximum context|context length|tokens exceed|"
    r"prompt is longer than", re.IGNORECASE
)
TOOL_PATTERNS = re.compile(r"content[- ]type|tool call|tool_call|AiError|unsupported", re.IGNORECASE)
UNAVAILABLE_PATTERNS = re.compile(
    r"model not found|model is unavailable|deprecated|does not exist|no such model|unavailable|not enabled|"
    r"no longer available|does not have access to model|not found for account",
    re.IGNORECASE,
)


@dataclass
class ProbeOutcome:
    """One classified synthetic probe."""

    state: str
    error_code: str = ""
    sanitized_error: str = ""
    reset_at: float | None = None
    latency_ms: int = 0
    answered: bool = False
    raw_state: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.state == "ok"


def classify_output(text: str, returncode: int = 0, *, tier: str = "text") -> ProbeOutcome:
    """Classify probe output into the section 3.3 taxonomy.

    The runner examines this structured result; it never greps a successful log
    for words such as ``quota``.
    """
    cleaned = STRIP_ANSI.sub("", text or "").strip()
    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    tail = "\n".join(lines[-3:]) if lines else ""
    reset_at = parse_reset(tail)
    error = sanitize_error(tail)

    if returncode != 0 and not tail:
        return ProbeOutcome("transport_error", "empty_output", "no output before exit", None)

    if TRANSPORT_PATTERNS.search(cleaned):
        return ProbeOutcome("transport_error", "transport", error, reset_at)
    if SAFETY_PATTERNS.search(cleaned):
        return ProbeOutcome("safety_blocked", "safety", error, reset_at)
    if TRIAL_KEY_PATTERNS.search(cleaned) and (TRIAL_LIMIT_PATTERNS.search(cleaned) or QUOTA_PATTERNS.search(cleaned)):
        # A trial key that has hit its limit is quota or rate limited, never
        # paid_only: the message may still offer an upgrade path, and the
        # route must come back when the limit resets.
        monthly = bool(TRIAL_LIMIT_PATTERNS.search(cleaned) or TRIAL_QUOTA_KEYWORDS.search(cleaned))
        state = "quota_exhausted" if monthly else "rate_limited"
        code = "quota" if state == "quota_exhausted" else "rate_limited"
        return ProbeOutcome(state, code, error, reset_at)
    # Before the paid check: Groq's size message ends with an offer to upgrade.
    if TOO_LARGE_PATTERNS.search(cleaned):
        return ProbeOutcome("too_large", "request_too_large", error, reset_at)
    if DAILY_ALLOWANCE_PATTERNS.search(cleaned):
        # Cloudflare: free again tomorrow, though the message offers a paid plan.
        return ProbeOutcome("quota_exhausted", "quota", error, reset_at or parse_reset("resets at utc midnight"))
    if reset_at is not None and TIMED_LIMIT_PATTERNS.search(tail) and not CREDIT_PATTERNS.search(cleaned):
        return ProbeOutcome("rate_limited", "rate_limited", error, reset_at)
    if FREE_SHARE_PATTERNS.search(cleaned):
        return ProbeOutcome("rate_limited", "rate_limited", error, reset_at or parse_reset(cleaned))
    if PAID_PATTERNS.search(cleaned):
        return ProbeOutcome("paid_only", "paid_only", error, reset_at)
    if CREDIT_PATTERNS.search(cleaned):
        return ProbeOutcome("credit_error", "credit_error", error, reset_at)
    if AUTH_PATTERNS.search(cleaned):
        return ProbeOutcome("auth_error", "auth_error", error, reset_at)
    if QUOTA_PATTERNS.search(cleaned):
        state = "quota_exhausted" if re.search(r"quota|usage limit|free (?:usage )?limit|exceeded|daily cap", cleaned, re.I) else "rate_limited"
        code = "quota" if state == "quota_exhausted" else "rate_limited"
        return ProbeOutcome(state, code, error, reset_at)
    if CAPACITY_PATTERNS.search(cleaned):
        return ProbeOutcome("capacity_limited", "capacity", error, reset_at)
    if UNAVAILABLE_PATTERNS.search(cleaned):
        return ProbeOutcome("unavailable", "unavailable", error, reset_at)
    if tier == "tool_call" and TOOL_PATTERNS.search(cleaned):
        return ProbeOutcome("tool_incompatible", "tool_payload", error, reset_at)
    # Success is evidence, not a mood: a nonzero exit is never ok, and a tool
    # probe is ok only when the command output it was told to produce appears.
    # A plain "OK" reply from a tool probe is not proof the shell tool ran.
    if returncode != 0:
        return ProbeOutcome("unknown", "nonzero_exit", error, reset_at)
    if tier == "tool_call":
        if "tooltest" in cleaned:
            return ProbeOutcome("ok", "", "", None, answered=True)
        return ProbeOutcome("unknown", "unrecognized", error, None)
    if "OK" in tail:
        return ProbeOutcome("ok", "", "", None, answered=True)
    return ProbeOutcome("unknown", "unrecognized", error, None)


#: How the harnesses mark what the provider told them.
REFUSAL_LINE = re.compile(r"^(?:! |\W{0,3}(?:[A-Za-z_.]*Error|error|ERROR)\b\s*:)")


def provider_words(log: str) -> str:
    """The part of a worker's log that can be a provider's refusal, for :func:`classify_output`.

    A log is mostly the model's own work. An "upgrade" in a program it had just printed made a free model
    count as a paid one, and a "403" in a test as a wrong key (Dec 2026). What the harness marks as an
    error near the end counts; without such a line only the very last ones do.
    """
    lines = [line.strip() for line in STRIP_ANSI.sub("", log or "").splitlines() if line.strip()]
    marked = [line for line in lines[-12:] if REFUSAL_LINE.match(line)]
    return "\n".join(marked or lines[-3:])


def sanitize_error(text: str) -> str:
    """Bounded sanitized error tail: whitespace-collapsed and credential-redacted.

    Probe inputs are fixed and synthetic, but a provider error can echo a
    request header, and a key must never reach the probes table.
    """
    return redact(re.sub(r"\s+", " ", text or "").strip())[:400]


def classify_http_probe(status: int, body: str, headers: dict[str, str] | None, *, tier: str = "text", provider: str = "") -> ProbeOutcome:
    """Classify an HTTP probe response."""
    state, code, extra = classify_http_status(status, body, headers, provider=provider)
    reset_at = None
    if state in {"rate_limited", "quota_exhausted", "capacity_limited"}:
        # The response headers carry the reset when the provider states one.
        reset_at = parse_retry_after(headers or {})
        # Provider-specific reset from extra
        if "reset_at" in extra:
            try:
                from datetime import datetime
                reset_at = datetime.fromisoformat(extra["reset_at"].replace("Z", "+00:00")).timestamp()
            except Exception:
                pass
    # Create outcome with extra info attached
    outcome = ProbeOutcome(state, code, sanitize_error(body), reset_at, answered=state == "ok")
    outcome.extra = extra
    return outcome


@dataclass
class RouteProbeState:
    """Latest probe state per tier for one route."""

    route_id: str
    text_state: str = "unknown"
    text_at: float | None = None
    text_reset_at: float | None = None
    tool_state: str = "unknown"
    tool_at: float | None = None
    tool_reset_at: float | None = None

    def stale(self, tier: str, now: float, idle: bool = False) -> bool:
        cadence = IDLE_CADENCE_S if idle else TEXT_CADENCE_S
        when = self.text_at if tier == "text" else self.tool_at
        if when is None:
            return True
        return (now - when) >= cadence

    def blocked_until(self, tier: str) -> float | None:
        """The reset a throttled tier sleeps until; each tier has its own."""
        if tier == "tool_call":
            return self.tool_reset_at
        return self.text_reset_at


class ProbeRunner:
    """Runs synthetic probes and records them, honouring cadence and resets."""

    def __init__(
        self,
        store: Store,
        executor: Callable[[str, str, float, str], CommandResult] | None = None,
        clock: Callable[[], float] = time.time,
        *,
        probe_cwd: str | None = None,
    ) -> None:
        self.store = store
        self.executor = executor
        self.clock = clock
        self.probe_cwd = probe_cwd
        # At most DIRECT_PROBE_MAX_CONCURRENT direct probes run at once.
        self._direct_probe_semaphore = threading.Semaphore(DIRECT_PROBE_MAX_CONCURRENT)

    # ------------------------------------------------------------- execution
    def execute(self, native_id: str, prompt: str, timeout: float) -> CommandResult:
        """Run one probe in an empty directory with closed stdin."""
        if self.executor is not None:
            return self.executor(native_id, prompt, timeout, self.probe_cwd or "")
        if self.probe_cwd:
            return _run_cli_probe(native_id, prompt, timeout, self.probe_cwd)
        directory = tempfile.mkdtemp(prefix="curator-probe-")
        try:
            return _run_cli_probe(native_id, prompt, timeout, directory)
        finally:
            _rmtree(directory)

    def probe_text(self, route: dict[str, Any] | Any, *, credential_id: str = "", org: str = "") -> ProbeOutcome:
        return self._probe(route, tier="text", prompt=TEXT_PROBE_PROMPT, timeout=TEXT_PROBE_TIMEOUT_S,
                           credential_id=credential_id, org=org)

    def probe_tool_call(self, route: dict[str, Any] | Any, *, credential_id: str = "", org: str = "") -> ProbeOutcome:
        return self._probe(route, tier="tool_call", prompt=TOOL_PROBE_PROMPT, timeout=TOOL_PROBE_TIMEOUT_S,
                           credential_id=credential_id, org=org)

    def _probe(
        self,
        route: dict[str, Any] | Any,
        *,
        tier: str,
        prompt: str,
        timeout: float,
        credential_id: str,
        org: str,
    ) -> ProbeOutcome:
        native_id = _native_id(route)
        route_id = _route_row_id(route)
        started = self.clock()
        try:
            result = self.execute(native_id, prompt, timeout)
            outcome = classify_output(f"{result.stdout}\n{result.stderr}", result.returncode, tier=tier)
        except Exception as exc:  # a launch failure is a transport failure
            outcome = ProbeOutcome("transport_error", "launch_failed", sanitize_error(str(exc)))
        latency = int((self.clock() - started) * 1000)
        outcome.latency_ms = latency
        self.record(route_id, tier, outcome, credential_id=credential_id, org=org)
        return outcome

    # ------------------------------------------------------------- direct probes
    def _get_provider_endpoint_and_key(self, provider: str) -> tuple[str, str] | None:
        """Get the OpenAI-compatible base URL and API key for a provider.

        The address is the provider's own unless its *_BASE_URL is set. Keys are read when needed,
        never logged or stored.
        """
        provider_key = provider.lower()
        if provider_key == "opencode":
            provider_key = "opencode_zen"
        env_map = {
            "openrouter": ("OPENROUTER_BASE_URL", "OPENROUTER_API_KEY"),
            "google": ("GEMINI_BASE_URL", "GEMINI_API_KEY"),
            "groq": ("GROQ_BASE_URL", "GROQ_API_KEY"),
            "cohere": ("COHERE_BASE_URL", "COHERE_API_KEY"),
            "nvidia": ("NVIDIA_BASE_URL", "NVIDIA_API_KEY"),
            "orcarouter": ("ORCAROUTER_BASE_URL", "ORCAROUTER_API_KEY"),
            "opencode_zen": ("OPENCODE_ZEN_BASE_URL", "OPENCODE_ZEN_API_KEY"),
            "cline_pass": ("CLINE_BASE_URL", "CLINE_API_KEY"),
            "cloudflare": ("CLOUDFLARE_BASE_URL", "CLOUDFLARE_API_TOKEN"),
            "huggingface": ("HUGGINGFACE_BASE_URL", "HUGGING_FACE_TOKEN"),
        }
        key_env = env_map.get(provider_key, (None, f"{provider_key.upper()}_API_KEY"))[1]
        api_key = os.environ.get(key_env, "")
        if not api_key:
            return None

        base_url_env = env_map.get(provider_key, (f"{provider_key.upper()}_BASE_URL", None))[0]
        base_url = os.environ.get(base_url_env, "").rstrip("/")

        defaults = {
            "openrouter": "https://openrouter.ai/api/v1",
            "google": "https://generativelanguage.googleapis.com/v1beta/openai",
            "groq": "https://api.groq.com/openai/v1",
            "cohere": "https://api.cohere.com/compatibility/v1",
            "nvidia": "https://integrate.api.nvidia.com/v1",
            "orcarouter": "https://api.orcarouter.ai/v1",
            "opencode_zen": "https://opencode.ai/zen/v1",
            "cline_pass": "https://api.cline.bot/v1",
            "huggingface": "https://router.huggingface.co/v1",
        }
        if os.environ.get("CLOUDFLARE_ACCOUNT_ID"):
            account = os.environ["CLOUDFLARE_ACCOUNT_ID"].strip()
            defaults["cloudflare"] = f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/v1"
        if not base_url:
            base_url = defaults.get(provider_key, "")
        if base_url and api_key:
            return base_url.rstrip("/"), api_key
        return None

    def direct_address(self, route: dict[str, Any] | Any) -> tuple[str, str] | None:
        """Where this model can be asked without a program, or None.

        OpenCode also lists models of others ("freepi/...", "duckai/..."). Its own address answers those
        with "add balance" although they are free through the program, so they are asked through it.
        """
        provider = str(route.get("provider_id") or "").lower()
        if provider == "opencode" and _native_id(route).partition("/")[0] != "opencode":
            return None
        return self._get_provider_endpoint_and_key(provider)

    def _model_for_provider(self, native_id: str, provider: str) -> str:
        """The name the provider itself uses: ours starts with the provider, "openrouter/maker/model"."""
        return native_id.partition("/")[2] or native_id

    def _direct_probe(
        self,
        route: dict[str, Any] | Any,
        *,
        tier: str,
        prompt: str,
    ) -> ProbeOutcome:
        """Probe a route directly via the provider's OpenAI-compatible endpoint.

        Local failures (connection errors, timeouts) return "probe_failed" state
        which does NOT demote or cool the route. At most DIRECT_PROBE_MAX_CONCURRENT
        direct probes run at once; callers that cannot get a slot within the
        window get a probe_failed outcome instead of stacking up.
        """
        native_id = _native_id(route)
        route_id = _route_row_id(route)
        provider = str(route.get("provider_id") or "").lower()

        # A free-tier route that answered billing-required is left alone for PAID_ONLY_AGAIN_S.
        cached = self._free_tier_paid_only_cached(route)
        if cached is not None:
            self.record_direct(route_id, tier, cached, provider=provider)
            return cached

        endpoint = self.direct_address(route)
        if endpoint is None:
            return ProbeOutcome("probe_failed", "no_endpoint", "provider endpoint not configured")

        base_url, api_key = endpoint
        url = f"{base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "Alpaca-Curator/0.1",
        }
        model_for_api = self._model_for_provider(native_id, provider)
        body = json.dumps({
            "model": model_for_api,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": DIRECT_PROBE_MAX_TOKENS,
            "temperature": 0,
        }).encode("utf-8")

        started = self.clock()
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        if not self._direct_probe_semaphore.acquire(timeout=DIRECT_PROBE_TIMEOUT_S):
            outcome = ProbeOutcome("probe_failed", "concurrency_limited", "direct probe concurrency limit reached", latency_ms=int((self.clock() - started) * 1000))
            self.record_direct(route_id, tier, outcome, provider=provider)
            return outcome
        try:
            try:
                with urllib.request.urlopen(req, timeout=DIRECT_PROBE_TIMEOUT_S) as resp:
                    resp_body = resp.read().decode("utf-8", "replace")
                    resp_headers = dict(resp.headers)
                    latency = int((self.clock() - started) * 1000)
                    outcome = classify_http_probe(resp.status, resp_body, resp_headers, tier=tier, provider=provider)
                    outcome.latency_ms = latency
                    self.record_direct(route_id, tier, outcome, provider=provider)
                    return outcome
            except urllib.error.HTTPError as exc:
                resp_body = exc.read().decode("utf-8", "replace") if exc.fp is not None else ""
                resp_headers = dict(exc.headers or {})
                latency = int((self.clock() - started) * 1000)
                outcome = classify_http_probe(exc.code, resp_body, resp_headers, tier=tier, provider=provider)
                outcome.latency_ms = latency
                self.record_direct(route_id, tier, outcome, provider=provider)
                return outcome
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
                # Local failure: connection reset, timeout, DNS error, etc.
                # This is "probe_failed" - does NOT demote or cool the route
                latency = int((self.clock() - started) * 1000)
                outcome = ProbeOutcome("probe_failed", "transport_error", sanitize_error(str(exc)), latency_ms=latency)
                self.record_direct(route_id, tier, outcome, provider=provider)
                return outcome
            except Exception as exc:
                # Any other unexpected error is also probe_failed
                latency = int((self.clock() - started) * 1000)
                outcome = ProbeOutcome("probe_failed", "error", sanitize_error(str(exc)), latency_ms=latency)
                self.record_direct(route_id, tier, outcome, provider=provider)
                return outcome
        finally:
            self._direct_probe_semaphore.release()

    def _free_tier_paid_only_cached(self, route: dict[str, Any] | Any) -> ProbeOutcome | None:
        """A free-tier route marked paid_only a moment ago is not asked again.

        Returns a cached paid_only outcome when the mark is younger than PAID_ONLY_AGAIN_S,
        else None so the route is probed again. The mark is set by
        record_direct when a free-tier route answers billing-required.
        """
        if not isinstance(route, dict):
            return None
        if not route.get("free_tier"):
            return None
        paid_only_at = route.get("free_tier_paid_only_at")
        if not paid_only_at:
            return None
        try:
            from datetime import datetime
            marked = datetime.fromisoformat(str(paid_only_at).replace("Z", "+00:00")).timestamp()
        except ValueError:
            return None
        if self.clock() - marked >= PAID_ONLY_AGAIN_S:
            return None
        return ProbeOutcome("paid_only", "billing_required", "free-tier route already marked paid_only a moment ago")

    def probe_direct_text(self, route: dict[str, Any] | Any) -> ProbeOutcome:
        """Direct text probe to provider endpoint."""
        return self._direct_probe(route, tier="text", prompt=TEXT_PROBE_PROMPT)

    def probe_direct_tool_call(self, route: dict[str, Any] | Any) -> ProbeOutcome:
        """Direct tool-call probe to provider endpoint."""
        return self._direct_probe(route, tier="tool_call", prompt=TOOL_PROBE_PROMPT)

    def record_direct(
        self,
        route_id: str,
        tier: str,
        outcome: ProbeOutcome,
        *,
        provider: str = "",
        credential_id: str = "",
        org: str = "",
        request_class: str = "direct_text",
    ) -> str:
        """Record a direct probe outcome with provider-specific fields."""
        probe_id = new_id("probe")
        # Store extra info in sanitized_error as JSON for probe_failed/extra fields
        extra = {}
        if hasattr(outcome, 'extra') and outcome.extra:
            extra = outcome.extra
        sanitized = outcome.sanitized_error
        if extra:
            sanitized = json.dumps({"error": outcome.sanitized_error, "extra": extra})
        self.store.execute(
            "INSERT INTO probes (id, route_id, tier, started_at, latency_ms, state, error_code, sanitized_error,"
            " reset_at, request_class, probe_version, credential_id, org)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                probe_id,
                route_id,
                tier,
                epoch_to_iso(self.clock()),
                outcome.latency_ms,
                outcome.state,
                outcome.error_code,
                sanitized,
                epoch_to_iso(outcome.reset_at) if outcome.reset_at else None,
                request_class,
                PROBE_VERSION,
                credential_id or None,
                org or None,
            ),
        )
        # Also update route_health with direct probe fields
        # probe_failed does NOT increment consecutive_failures (it's our local failure, not provider state)
        is_probe_failed = outcome.state == "probe_failed"
        self.store.execute(
            "UPDATE routes SET direct_probe_at=?, direct_probe_state=?, direct_probe_error=?,"
            " direct_probe_reset_at=?, direct_probe_consecutive_failures=CASE "
            "WHEN ?='ok' THEN 0 "
            "WHEN ? THEN direct_probe_consecutive_failures "
            "ELSE direct_probe_consecutive_failures+1 END"
            " WHERE id=?",
            (
                epoch_to_iso(self.clock()),
                outcome.state,
                outcome.sanitized_error[:400] if outcome.sanitized_error else None,
                epoch_to_iso(outcome.reset_at) if outcome.reset_at else None,
                outcome.state,
                is_probe_failed,
                route_id,
            ),
        )
        if outcome.state == "ok":
            self.store.execute("UPDATE route_health SET cooldown_until=NULL, updated_at=? WHERE route_id=?",
                               (epoch_to_iso(self.clock()), route_id))
        # A free-tier route that answered billing-required is marked paid_only:
        # it is asked again after PAID_ONLY_AGAIN_S. An older mark is refreshed; a fresh mark stays put so a check that re-marks it
        # does not push the deadline forward forever.
        if outcome.state == "paid_only":
            row = self.store.fetchone("SELECT free_tier, free_tier_paid_only_at FROM routes WHERE id=?", (route_id,))
            if row is not None and row.get("free_tier"):
                existing = row.get("free_tier_paid_only_at")
                already_fresh = False
                if existing:
                    try:
                        from datetime import datetime
                        marked = datetime.fromisoformat(str(existing).replace("Z", "+00:00")).timestamp()
                        already_fresh = self.clock() - marked < PAID_ONLY_AGAIN_S
                    except ValueError:
                        already_fresh = False
                if not already_fresh:
                    self.store.execute(
                        "UPDATE routes SET free_tier_paid_only_at=? WHERE id=?",
                        (epoch_to_iso(self.clock()), route_id),
                    )
        return probe_id

    # ------------------------------------------------------------- recording
    def record(
        self,
        route_id: str,
        tier: str,
        outcome: ProbeOutcome,
        *,
        credential_id: str = "",
        org: str = "",
        request_class: str = "one_line_text",
    ) -> str:
        probe_id = new_id("probe")
        self.store.execute(
            "INSERT INTO probes (id, route_id, tier, started_at, latency_ms, state, error_code, sanitized_error,"
            " reset_at, request_class, probe_version, credential_id, org)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                probe_id,
                route_id,
                tier,
                # The injected clock, not the wall clock: cadence and reset
                # tests freeze time, and a probe row must agree with it.
                epoch_to_iso(self.clock()),
                outcome.latency_ms,
                outcome.state,
                outcome.error_code,
                outcome.sanitized_error,
                epoch_to_iso(outcome.reset_at) if outcome.reset_at else None,
                request_class,
                PROBE_VERSION,
                credential_id or None,
                org or None,
            ),
        )
        return probe_id

    # ------------------------------------------------------------- state
    def state_for(self, route_id: str) -> RouteProbeState:
        """Latest probe state per tier, ignoring 'probe_failed' rows.

        'probe_failed' means a local failure (our timeout, connection reset,
        no probe slot) - it does NOT demote a working model. Only real provider
        responses (ok, quota_exhausted, etc.) affect the route's state.
        """
        state = RouteProbeState(route_id=route_id)
        for row in self.store.fetchall(
            "SELECT tier, state, started_at, reset_at FROM probes WHERE route_id=? ORDER BY started_at DESC",
            (route_id,),
        ):
            # Ignore probe_failed rows - they are local failures, not provider state
            if row["state"] == "probe_failed":
                continue
            when = _iso_epoch(row["started_at"])
            reset = _iso_epoch(row["reset_at"])
            if row["tier"] == "text" and state.text_at is None:
                state.text_state, state.text_at, state.text_reset_at = row["state"], when, reset
            elif row["tier"] == "tool_call" and state.tool_at is None:
                state.tool_state, state.tool_at, state.tool_reset_at = row["state"], when, reset
            if state.text_at is not None and state.tool_at is not None:
                break
        return state

    def due(self, route_id: str, tier: str, now: float | None = None, idle: bool = False) -> bool:
        """Cadence gate: a route with a known reset sleeps until that reset."""
        moment = now if now is not None else self.clock()
        state = self.state_for(route_id)
        blocked = state.blocked_until(tier)
        if blocked is not None and moment < blocked:
            return False
        return state.stale(tier, moment, idle=idle)

    def chat_eligible(self, route_id: str) -> bool:
        """Text-tier success is chat eligibility, not job eligibility."""
        return self.state_for(route_id).text_state == "ok"

    def job_eligible(self, route_id: str) -> bool:
        """Agent jobs require a successful tool-call probe."""
        return self.state_for(route_id).tool_state == "ok"

    def learn_concurrency(self, group: str, current: int, probe_id: str | None = None, *, lower: bool = False) -> int:
        """Conservative concurrency learning for one account group.

        A 429 lowers the limit immediately; recovery is a slow additive
        increase that requires sustained successful observations.
        """
        next_value = max(1, current - 1) if lower else current + 1
        existing = self.store.fetchone("SELECT limit_value FROM provider_limits WHERE group_id=?", (group,))
        if existing is None:
            self.store.execute(
                "INSERT INTO provider_limits (group_id, limit_value, learned_at, evidence_probe_id, recovery_state)"
                " VALUES (?,?,?,?,?)",
                (group, next_value, utc_now_iso(), probe_id, "lowered" if lower else "raised"),
            )
            return next_value
        self.store.execute(
            "UPDATE provider_limits SET limit_value=?, learned_at=?, evidence_probe_id=?, recovery_state=?"
            " WHERE group_id=?",
            (next_value, utc_now_iso(), probe_id, "lowered" if lower else "raised", group),
        )
        return next_value

    def learned_limit(self, group: str, default: int) -> int:
        row = self.store.fetchone("SELECT limit_value FROM provider_limits WHERE group_id=?", (group,))
        return int(row["limit_value"]) if row else default


def _run_cli_probe(native_id: str, prompt: str, timeout: float, cwd: str) -> CommandResult:
    """The reference one-line probe: ``opencode run --auto -m <id> <prompt>``."""
    import subprocess

    from .harness import OPENCODE_BIN, _connection

    to, secret = _connection() or ([], {})
    proc = subprocess.run(
        [OPENCODE_BIN, "run", *to, "--auto", "-m", native_id, prompt],
        cwd=cwd or None,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True, errors="replace",
        timeout=timeout,
        env={**os.environ, **secret},
    )
    return CommandResult([OPENCODE_BIN, "run"], proc.returncode, proc.stdout, proc.stderr)


def _rmtree(path: str) -> None:
    with contextlib.suppress(OSError):
        Path(path).rmdir()


def _native_id(route: dict[str, Any] | Any) -> str:
    if isinstance(route, dict):
        return str(route.get("native_id") or "")
    return str(getattr(route, "native_id", ""))


def _route_row_id(route: dict[str, Any] | Any) -> str:
    if isinstance(route, dict):
        return str(route.get("id") or route.get("route_id") or "")
    return str(getattr(route, "route_id", "") or getattr(route, "id", ""))


def _iso_epoch(value: str | None) -> float | None:
    from datetime import datetime

    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def harness_executor(client: HarnessClient, cwd: str) -> Callable[[str, str, float, str], CommandResult]:
    """Probe executor that runs through a real harness client."""
    return lambda native_id, prompt, timeout, _cwd: client.probe(native_id, prompt, cwd=cwd, timeout=timeout)
