"""Provider registry, capability caveats, and quota visibility.

The registry is built around what each provider actually exposes; it never
invents a remaining-quota number for a provider that has no quota API. A stored
account record is ``(provider, adapter, credential reference, account group,
organization)`` where the credential reference is an opaque ID plus a hash and
never a key value. API and header evidence outranks a probe, and a probe
outranks a stale snapshot.

Provider-level caveats live here too. A caveat describes how a hosted provider
handles a request class, never how strong a model is, so it is recorded once
per provider and applied by the routing policy.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from .store import Store, epoch_to_iso, new_id, utc_now_iso

USER_AGENT = "Alpaca-Curator/0.1"

# Evidence sources ranked by trust: an API or header beats a probe, and a probe
# beats a stale snapshot. A job error is real evidence for that job's route.
SOURCE_RANK = {"api": 3, "header": 3, "job_error": 2, "probe": 1}
STALE_AFTER_S = 6 * 3600

# Providers with a real balance/quota API. Everything else is probe-and-parse.
PROVIDER_SPECS: dict[str, dict[str, Any]] = {
    "openrouter": {
        "adapter": "openrouter_api",
        "quota_api": "GET https://openrouter.ai/api/v1/credits",
        "free_headers": ("X-RateLimit-Limit", "X-RateLimit-Remaining", "X-RateLimit-Reset"),
        "free_group": "openrouter-free-daily",
        "default_reset": "00:00 UTC",
    },
    "orcarouter": {
        "adapter": "orcarouter_api",
        "quota_api": "GET https://orcarouter.ai/api/v1/key",
        "free_group": "orcarouter-free",
        "default_reset": None,
        "vision_caveat": (
            "Hosted OrcaRouter graphics and image attachments are unreliable: an attachment can be "
            "dropped or rejected by the provider, so a clean vision route is preferred."
        ),
    },
    "opencode": {"adapter": "opencode_cli", "quota_api": None, "free_group": "opencode-shared-rolling"},
    "opencode_zen": {"adapter": "opencode_zen_api", "quota_api": None, "free_group": "opencode-zen-rolling"},
    "nvidia": {
        "adapter": "nvidia_nim",
        "quota_api": None,
        "free_group": "nvidia-nim-account",
        "vision_caveat": (
            "Hosted NVIDIA NIM graphics and image attachments are unreliable: an attachment can be "
            "dropped or rejected by the provider, so a clean vision route is preferred."
        ),
    },
    "google": {"adapter": "google_api", "quota_api": None, "free_group": "google-per-model-daily"},
    "cohere": {"adapter": "cohere_api", "quota_api": None, "free_group": "cohere-trial-monthly"},
    "cloudflare": {"adapter": "cloudflare_api", "quota_api": None, "free_group": "cloudflare-plan"},
    "groq": {"adapter": "groq_api", "quota_api": None, "free_group": "groq-account"},
    "huggingface": {"adapter": "huggingface_api", "quota_api": None, "free_group": "huggingface-credits"},
    "local_proxy": {"adapter": "local_proxy", "quota_api": None, "free_group": "local:single-gpu"},
}

_DURATION_UNIT = r"(?:hours?|minutes?|seconds?|h|hr|hrs|m|min|mins|s|sec|secs?)"
RETRY_IN = re.compile(
    r"retry in ([0-9]+(?:\s*" + _DURATION_UNIT + r")?(?:\s*[0-9]+\s*" + _DURATION_UNIT + r")*)",
    re.IGNORECASE,
)
RESETS_AT_UTC_MIDNIGHT = re.compile(r"used up your daily free allocation|resets? at (?:UTC midnight|midnight UTC|00:00 UTC)|free-models-per-day", re.IGNORECASE)
DURATION_PART = re.compile(r"([0-9]+)\s*(hours?|minutes?|seconds?|h|hr|hrs|m|min|mins|s|sec|secs?)", re.IGNORECASE)
# Credential-shaped substrings that must never be persisted or displayed.
SECRET_PATTERNS = (
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-]{8,}"),
    re.compile(r"(?i)(api[_-]?key\s*[=:]\s*)[A-Za-z0-9._\-]{8,}"),
    re.compile(r"sk-[A-Za-z0-9]{8,}"),
    re.compile(r"AIza[A-Za-z0-9_\-]{10,}"),
    re.compile(r"nvapi-[A-Za-z0-9_\-]{10,}"),
    re.compile(r"gsk_[A-Za-z0-9_\-]{10,}"),
    re.compile(r"hf_[A-Za-z0-9_\-]{10,}"),
)


def provider_vision_caveat(provider: str) -> str | None:
    """The provider's graphics and image attachment caveat, if it has one.

    The caveat describes how a hosted provider handles an attachment, never
    how strong a model is, so it is recorded once per provider. A provider
    without the key has no caveat, and a local provider never has one: a
    local GPU vision model is not a hosted attachment path.
    """
    spec = PROVIDER_SPECS.get(provider) or {}
    caveat = spec.get("vision_caveat")
    return str(caveat) if caveat else None


def redact(text: str) -> str:
    """Strip credential-shaped substrings from an error before storing it."""
    cleaned = text or ""
    for pattern in SECRET_PATTERNS:
        cleaned = pattern.sub(lambda m: (m.groups()[0] if m.groups() else "") + "[redacted]", cleaned)
    return cleaned[:2000]


def credential_ref(provider: str, label: str) -> str:
    """Opaque credential reference. The key value never reaches the store."""
    return f"{provider}:{label}"


def credential_hash(secret: str) -> str:
    """Hash-only comparison for credential imports (section 3.4)."""
    return hashlib.sha256(secret.encode()).hexdigest()[:32]


def parse_reset(text: str, now_epoch: float | None = None) -> float | None:
    """Parse a relative reset message into an exact UTC epoch.

    ``retry in 9h51m`` and ``retry in 13h`` are per-model Google quota
    messages, ``retry in 2 hours 15 minutes`` the spelled-out form, and a bare
    13-digit number after ``retry in`` a millisecond epoch (an absolute time).
    Never a rounded guess.
    """
    if not text:
        return None
    now = now_epoch if now_epoch is not None else time.time()
    match = RETRY_IN.search(text)
    if not match:
        if RESETS_AT_UTC_MIDNIGHT.search(text):
            return (int(now) // 86400 + 1) * 86400.0
        return None
    phrase = match.group(1).strip()
    if re.fullmatch(r"\d{12,}", phrase):
        epoch = int(phrase) / 1000.0
        return epoch if now - 86400 <= epoch <= now + 366 * 86400 else None
    seconds = 0.0
    found = False
    for part in DURATION_PART.finditer(phrase):
        value = int(part.group(1))
        unit = part.group(2).lower()
        found = True
        if unit.startswith("h"):
            seconds += value * 3600
        elif unit.startswith("m"):
            seconds += value * 60
        else:
            seconds += value
    if not found:
        return None
    return now + seconds


def parse_retry_after(headers: dict[str, str], now_epoch: float | None = None) -> float | None:
    """Retry-After as seconds or as an HTTP date; both become exact epochs."""
    raw = (headers or {}).get("Retry-After") or (headers or {}).get("retry-after")
    if not raw:
        return None
    raw = raw.strip()
    if re.fullmatch(r"\d+", raw):
        now = now_epoch if now_epoch is not None else time.time()
        return now + int(raw)
    try:
        stamp = datetime.strptime(raw, "%a, %d %b %Y %H:%M:%S %Z").replace(tzinfo=UTC)
    except ValueError:
        return None
    return stamp.timestamp()


# Provider-specific 429 patterns for reset time parsing
FREEPI_DAILY_CAP = re.compile(r"daily[_-]?cap.*resets? at utc midnight", re.IGNORECASE)
OPENROUTER_FREE_DAILY = re.compile(r"free-models-per-day|openrouter_free_tier_daily", re.IGNORECASE)
DUCKAI_COOLDOWN = re.compile(r"cooling down or daily cap reached", re.IGNORECASE)
GOOGLE_HIGH_DEMAND = re.compile(r"high demand", re.IGNORECASE)
GROQ_REQUEST_LIMIT = re.compile(r"limit (\d+), requested (\d+)", re.IGNORECASE)
MODEL_NO_LONGER_AVAILABLE = re.compile(r"no longer available|unavailable for free|no provider serves this model|does not have access to model", re.IGNORECASE)
BILLING_REQUIRED = re.compile(r"billing (?:is )?required|plan does not include|requires (?:a )?paid", re.IGNORECASE)

#: The provider lets this model be used for nothing without paying. Google says so as a used-up quota "limit: 0",
#: Cloudflare as a refusal. Taken for a passing thing, such models were given a job every quarter of an hour,
#: two minutes each: 34 times in three days for a single one (Dec 2026).
NO_FREE_SHARE = re.compile(
    r"\blimit:\s*0(?![\d.])|not available on the [\w ]*free plan|upgrade to access this model", re.IGNORECASE
)


def _parse_groq_limit(body: str) -> int | None:
    """Extract max request tokens from Groq 413/429 error."""
    match = GROQ_REQUEST_LIMIT.search(body)
    if match:
        try:
            return int(match.group(1))
        except (ValueError, IndexError):
            return None
    return None


def _parse_google_retry(body: str, now_epoch: float | None = None) -> float | None:
    """Parse Google's relative retry message into exact UTC epoch."""
    return parse_reset(body, now_epoch)


def _parse_ratelimit_reset_epoch(body: str, headers: dict[str, str] | None = None) -> float | None:
    """Parse X-RateLimit-Reset (epoch ms or seconds) from headers or JSON body."""
    raw = None
    if headers:
        for k, v in headers.items():
            if k.lower() == "x-ratelimit-reset" and v:
                raw = str(v).strip()
                break
    if not raw and body:
        m = re.search(r'"X-RateLimit-Reset"\s*:\s*"?(\d{10,16})"?', body, re.IGNORECASE)
        if m:
            raw = m.group(1)
    if not raw or not raw.isdigit():
        return None
    val = int(raw)
    if val > 10**12:
        return val / 1000.0
    return float(val)


def classify_http_status(status: int, body: str = "", headers: dict[str, str] | None = None, *, provider: str = "") -> tuple[str, str, dict[str, Any]]:
    """Classify an HTTP response into (state, code, extra) for the health taxonomy.

    A Cloudflare 403 with error code 1010 is a User-Agent block, not a bad key;
    only after the User-Agent is fixed does a 401 identify a real key problem
    such as ``api_key_expired``.

    Returns extra dict with optional keys: reset_at, max_request_tokens, paid_only_daily.
    """
    headers = headers or {}
    text = body or ""
    lowered = text.lower()
    extra: dict[str, Any] = {}

    if status == 200:
        return "ok", "", extra
    if NO_FREE_SHARE.search(text):
        return "paid_only", "no_free_share", extra
    if status == 429:
        if "capacity" in lowered or "retry shortly" in lowered:
            return "capacity_limited", "capacity", extra
        # Provider-specific 429 handling (check these BEFORE generic patterns)
        if OPENROUTER_FREE_DAILY.search(text):
            reset_epoch = _parse_ratelimit_reset_epoch(text, headers)
            extra["reset_at"] = (
                epoch_to_iso(reset_epoch)
                if reset_epoch and reset_epoch > time.time()
                else _next_utc_midnight(now_epoch=time.time())
            )
            return "quota_exhausted", "openrouter_free_daily_cap", extra
        if provider == "freepi" and FREEPI_DAILY_CAP.search(text):
            # Freepi daily cap resets at UTC midnight
            reset_at = _next_utc_midnight(now_epoch=time.time())
            extra["reset_at"] = reset_at
            return "quota_exhausted", "freepi_daily_cap", extra
        if provider == "duckai" and DUCKAI_COOLDOWN.search(text):
            # Duck.ai cooldown: retry in 15 minutes
            reset_at = epoch_to_iso(time.time() + 15 * 60)
            extra["reset_at"] = reset_at
            return "rate_limited", "duckai_cooldown", extra
        if provider == "google":
            # Google quota is per model, not per account
            # "high demand" = 503 handled below, 429 with relative time = per-model quota
            reset_epoch = _parse_google_retry(text)
            if reset_epoch:
                extra["reset_at"] = epoch_to_iso(reset_epoch)
            return "quota_exhausted", "google_per_model_quota", extra
        if provider == "groq":
            # Groq request size limit: "Limit 7000, Requested 10544"
            max_tokens = _parse_groq_limit(text)
            if max_tokens:
                extra["max_request_tokens"] = max_tokens
                return "too_large", "request_too_large", extra
        # "rate limit" contains "limit": a rate-limit message is checked before
        # the quota branch, or every 429 that names its own limit reads as spent.
        if "rate limit" in lowered or "rate_limit" in lowered or "too many requests" in lowered:
            return "rate_limited", "http_429", extra
        if "quota" in lowered or "limit" in lowered:
            return "quota_exhausted", "quota", extra
        return "rate_limited", "http_429", extra
    if status in (401, 403):
        if "1010" in text or "error code: 1010" in lowered:
            return "unavailable", "user_agent_blocked", extra
        if "api_key_expired" in lowered or "invalid api key" in lowered:
            return "unavailable", "auth_failed", extra
        if BILLING_REQUIRED.search(text):
            return "paid_only", "billing_required", extra
        if status == 403:
            return "unavailable", "forbidden", extra
        return "unavailable", "auth_failed", extra
    if status == 402:
        # Check for billing required patterns even on 402
        if BILLING_REQUIRED.search(text):
            return "paid_only", "billing_required", extra
        return "paid_only", "payment_required", extra
    if status in (404, 410):
        if MODEL_NO_LONGER_AVAILABLE.search(text):
            return "unavailable", "tombstone", extra
        return "unavailable", "model_not_found", extra
    if status == 413 or "too large" in lowered or "request too large" in lowered:
        max_tokens = _parse_groq_limit(text)
        if max_tokens:
            extra["max_request_tokens"] = max_tokens
        return "too_large", "request_too_large", extra
    if status == 503 and provider == "google" and GOOGLE_HIGH_DEMAND.search(text):
        extra["reset_at"] = epoch_to_iso(time.time() + 5 * 60)
        return "capacity_limited", "google_high_demand", extra
    if status in (500, 502, 503, 504) or status == 0:
        return "transport_error", f"http_{status}", extra
    return "unknown", f"http_{status}", extra


def _next_utc_midnight(now_epoch: float) -> str:
    """Return ISO timestamp for next UTC midnight."""
    moment = datetime.fromtimestamp(now_epoch, tz=UTC)
    midnight = moment.replace(hour=0, minute=0, second=0, microsecond=0)
    if moment >= midnight:
        midnight += timedelta(days=1)
    return midnight.isoformat(timespec="seconds")


@dataclass
class Snapshot:
    """One observed quota/credit state for one account."""

    account_id: str
    source: str
    observed_at: str
    remaining_json: str = "{}"
    reset_at: str | None = None
    raw_sanitized: str = ""

    @property
    def rank(self) -> int:
        return SOURCE_RANK.get(self.source, 0)

    def remaining(self) -> dict[str, Any]:
        try:
            return json.loads(self.remaining_json)
        except (TypeError, ValueError):
            return {}


class ProviderRegistry:
    """Accounts, credential references, and ranked quota snapshots."""

    def __init__(self, store: Store, clock: Callable[[], float] = time.time) -> None:
        self.store = store
        self.clock = clock

    # ------------------------------------------------------------- accounts
    def ensure_provider(self, provider: str) -> str:
        spec = PROVIDER_SPECS.get(provider, {"adapter": provider, "free_group": f"{provider}-account"})
        existing = self.store.fetchone("SELECT id FROM providers WHERE id=?", (provider,))
        if existing is None:
            self.store.execute(
                "INSERT INTO providers (id, adapter, account_group, enabled, privacy_class, config_version, created_at)"
                " VALUES (?,?,?,1,'hosted',1,?)",
                (provider, spec["adapter"], spec.get("free_group", provider), utc_now_iso()),
            )
        return provider

    def register_account(
        self,
        provider: str,
        *,
        label: str,
        secret: str,
        org: str = "",
        auth_source: str = "env",
        active: bool = True,
    ) -> str:
        """Register or refresh an account. The secret is hashed, never stored."""
        self.ensure_provider(provider)
        ref = credential_ref(provider, label)
        digest = credential_hash(secret)
        existing = self.store.fetchone(
            "SELECT id, credential_hash FROM provider_accounts WHERE provider_id=? AND credential_ref=?",
            (provider, ref),
        )
        if existing is None:
            account_id = new_id("acct")
            self.store.execute(
                "INSERT INTO provider_accounts (id, provider_id, credential_ref, credential_hash, label, org, active,"
                " auth_source, config_version, created_at) VALUES (?,?,?,?,?,?,?,?,1,?)",
                (
                    account_id,
                    provider,
                    ref,
                    digest,
                    label,
                    org,
                    int(active),
                    auth_source,
                    utc_now_iso(),
                ),
            )
            return account_id
        # Hash-only comparison: update the reference only when the secret changed.
        if existing["credential_hash"] != digest:
            self.store.execute(
                "UPDATE provider_accounts SET credential_hash=?, active=?, auth_source=?, config_version=config_version+1"
                " WHERE id=?",
                (digest, int(active), auth_source, existing["id"]),
            )
        elif not existing.get("active") and active:
            self.store.execute(
                "UPDATE provider_accounts SET active=1 WHERE id=?", (existing["id"],)
            )
        return existing["id"]

    def set_active(self, provider: str, account_id: str) -> None:
        """One active credential per integration; the others stay registered."""
        owned = self.store.fetchone(
            "SELECT id FROM provider_accounts WHERE id=? AND provider_id=?", (account_id, provider)
        )
        if owned is None:
            # An account id from another provider would deactivate this
            # provider's credential and activate a stranger's.
            raise KeyError(f"account {account_id} is not registered under provider {provider}")
        self.store.execute(
            "UPDATE provider_accounts SET active=0 WHERE provider_id=?", (provider,)
        )
        self.store.execute("UPDATE provider_accounts SET active=1 WHERE id=?", (account_id,))

    def accounts(self, provider: str, active_only: bool = False) -> list[dict[str, Any]]:
        sql = "SELECT * FROM provider_accounts WHERE provider_id=?"
        if active_only:
            sql += " AND active=1"
        return self.store.fetchall(sql + " ORDER BY created_at", (provider,))

    def active_account(self, provider: str) -> dict[str, Any] | None:
        rows = self.accounts(provider, active_only=True)
        return rows[0] if rows else None

    # ------------------------------------------------------------- snapshots
    def record_status(
        self,
        account_id: str,
        *,
        source: str,
        remaining: dict[str, Any] | None = None,
        reset_at: str | None = None,
        raw_sanitized: str = "",
        observed_at: str | None = None,
    ) -> str:
        if source not in SOURCE_RANK:
            raise ValueError(f"unknown status source: {source}")
        snapshot_id = new_id("pstat")
        self.store.execute(
            "INSERT INTO provider_status (id, account_id, observed_at, source, remaining_json, reset_at,"
            " raw_sanitized_json) VALUES (?,?,?,?,?,?,?)",
            (
                snapshot_id,
                account_id,
                observed_at or utc_now_iso(),
                source,
                json.dumps(remaining or {}, sort_keys=True),
                reset_at,
                redact(raw_sanitized),
            ),
        )
        return snapshot_id

    def status_for_account(self, account_id: str, limit: int = 20) -> list[Snapshot]:
        rows = self.store.fetchall(
            "SELECT * FROM provider_status WHERE account_id=? ORDER BY observed_at DESC LIMIT ?",
            (account_id, limit),
        )
        return [
            Snapshot(
                account_id=row["account_id"],
                source=row["source"],
                observed_at=row["observed_at"],
                remaining_json=row["remaining_json"],
                reset_at=row["reset_at"],
                raw_sanitized=row["raw_sanitized_json"] or "",
            )
            for row in rows
        ]

    def ranked_status(self, provider: str, now_epoch: float | None = None) -> Snapshot | None:
        """Best current snapshot for a provider: source rank, then recency.

        A stale snapshot loses to any fresher probe result, and an account
        with no snapshot reports nothing rather than an invented number.
        """
        now = now_epoch if now_epoch is not None else self.clock()
        best: Snapshot | None = None
        best_key: tuple[int, float] | None = None
        # An inactive account's snapshots are history, not current capacity.
        for account in self.accounts(provider, active_only=True):
            for snapshot in self.status_for_account(account["id"]):
                observed = _iso_epoch(snapshot.observed_at)
                if observed is not None and now - observed > STALE_AFTER_S:
                    continue
                key = (snapshot.rank, observed or 0.0)
                if best_key is None or key > best_key:
                    best, best_key = snapshot, key
        return best

    def provider_report(self, provider: str, now_epoch: float | None = None) -> dict[str, Any]:
        """Sanitized provider status for the dashboard: never a key value."""
        snapshot = self.ranked_status(provider, now_epoch)
        spec = PROVIDER_SPECS.get(provider, {})
        account = self.active_account(provider)
        report: dict[str, Any] = {
            "provider": provider,
            "adapter": spec.get("adapter", provider),
            "quota_api": spec.get("quota_api"),
            "free_group": spec.get("free_group"),
            "account_label": account["label"] if account else None,
            "org": (account or {}).get("org") or "",
            "accounts": [
                {"label": row["label"], "org": row["org"], "active": bool(row["active"])}
                for row in self.accounts(provider)
            ],
        }
        if snapshot is not None:
            report.update(
                {
                    "source": snapshot.source,
                    "observed_at": snapshot.observed_at,
                    "remaining": snapshot.remaining(),
                    "reset_at": snapshot.reset_at,
                }
            )
        return report


def _iso_epoch(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


# ---------------------------------------------------------------------- pollers
HttpGet = Callable[..., Any]
HttpPost = Callable[..., Any]


def poll_openrouter(
    key: str,
    http_get: HttpGet,
    http_post: HttpPost,
    *,
    now_epoch: float | None = None,
    record: Callable[[dict[str, Any], str | None, str], str] | None = None,
    account_id: str = "openrouter:default",
) -> dict[str, Any]:
    """OpenRouter credits plus the free-request headers from one tiny call.

    The free daily group exposes ``X-RateLimit-Limit``, ``-Remaining`` and
    ``-Reset`` on every response, and repeats them inside 429 error metadata.
    """
    now = now_epoch if now_epoch is not None else time.time()
    headers = {"Authorization": f"Bearer {key}", "User-Agent": USER_AGENT}
    credits = http_get("https://openrouter.ai/api/v1/credits", headers=headers, timeout=30.0)
    remaining: dict[str, Any] = {}
    reset_at: str | None = None
    if credits.status == 200:
        try:
            data = json.loads(credits.body)["data"]
            remaining["paid_credit_usd"] = round(data["total_credits"] - data["total_usage"], 4)
        except Exception:
            pass
    body = json.dumps(
        {
            "model": "recursive/flint-v1.0:free",
            "messages": [{"role": "user", "content": "OK"}],
            "max_tokens": 1,
        }
    )
    headers["Content-Type"] = "application/json"
    probe = http_post(
        "https://openrouter.ai/api/v1/chat/completions",
        body=body,
        headers=headers,
        timeout=60.0,
    )
    merged = dict(probe.headers or {})
    try:
        metadata = json.loads(probe.body).get("error", {}).get("metadata", {}).get("headers", {})
        if isinstance(metadata, dict):
            merged.update(metadata)
    except Exception:
        pass
    limit = merged.get("X-RateLimit-Limit") or merged.get("x-ratelimit-limit")
    left = merged.get("X-RateLimit-Remaining") or merged.get("x-ratelimit-remaining")
    reset_header = merged.get("X-RateLimit-Reset") or merged.get("x-ratelimit-reset")
    if limit is not None:
        remaining["free_requests_limit"] = limit
    if left is not None:
        remaining["free_requests_remaining"] = left
    if reset_header is not None:
        if re.fullmatch(r"\d+", str(reset_header)):
            reset_at = _epoch_to_iso(int(reset_header))
        else:
            reset_at = _epoch_to_iso(parse_retry_after({"Retry-After": str(reset_header)}, now) or now)
    elif probe.status == 429:
        # The provider gives no better timestamp: the free daily group resets
        # at 00:00 UTC (section 3.3).
        reset_at = _next_utc_midnight(now)
    result = {
        "provider": "openrouter",
        "source": "api" if credits.status == 200 else "header",
        "remaining": remaining,
        "reset_at": reset_at,
        "raw_sanitized": redact(probe.body or "")[:400],
        "probe_status": probe.status,
    }
    if record is not None:
        result["snapshot_id"] = record(remaining, reset_at, result["source"])
    return result


def poll_orcarouter(
    key: str,
    http_get: HttpGet,
    *,
    now_epoch: float | None = None,
    record: Callable[[dict[str, Any], str | None, str], str] | None = None,
    account_id: str = "orcarouter:default",
) -> dict[str, Any]:
    """OrcaRouter key limits. Free capacity is not exposed and is probed."""
    headers = {"Authorization": f"Bearer {key}", "User-Agent": USER_AGENT}
    response = http_get("https://orcarouter.ai/api/v1/key", headers=headers, timeout=30.0)
    remaining: dict[str, Any] = {}
    if response.status == 200:
        try:
            data = json.loads(response.body)["data"]
            remaining["daily_limit_remaining"] = data.get("limit_remaining")
            remaining["daily_limit"] = data.get("limit")
        except Exception:
            pass
    result = {
        "provider": "orcarouter",
        "source": "api" if response.status == 200 else "probe",
        "remaining": remaining,
        "reset_at": None,
        "raw_sanitized": redact(response.body or "")[:400],
    }
    if record is not None:
        result["snapshot_id"] = record(remaining, None, result["source"])
    return result


def poll_provider(
    provider: str,
    key: str | None,
    http_get: HttpGet,
    http_post: HttpPost | None = None,
    *,
    now_epoch: float | None = None,
) -> dict[str, Any]:
    """Poll the provider's own quota API, or report that it has none."""
    if provider == "openrouter" and key and http_post is not None:
        return poll_openrouter(key, http_get, http_post, now_epoch=now_epoch)
    if provider == "orcarouter" and key:
        return poll_orcarouter(key, http_get, now_epoch=now_epoch)
    return {
        "provider": provider,
        "source": "probe",
        "remaining": {},
        "reset_at": None,
        "raw_sanitized": "",
        "note": "no quota API; one-line probe evidence only",
    }


def _epoch_to_iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, tz=UTC).isoformat(timespec="seconds")


def providers_for_routes(routes: Iterable[Any]) -> list[str]:
    """Distinct providers referenced by a set of route rows or dataclasses."""
    names: list[str] = []
    for route in routes:
        provider = route.get("provider") if isinstance(route, dict) else getattr(route, "provider", None)
        if provider and provider not in names:
            names.append(provider)
    return names
