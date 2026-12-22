"""Pure pricing and model-identity helpers for the curator.

All money is integer micro-USD per 1M tokens (the same unit as
``curator.policy.PAID_LAST_RESORT_PRICES``: $0.02/1M = 20_000,
$0.15/1M = 150_000). This module has no I/O and no store dependency.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from typing import Any

# Leading provider/namespace prefixes stripped when normalizing a native model id
# to a comparable canonical model slug.
_PROVIDER_PREFIXES = (
    "openrouter/",
    "orcarouter/",
    "nvidia/",
    "opencode/",
    "freepi/",
    "duckai/",
    "cloudflare-ai-gateway/",
    "cloudflare-workers-ai/",
    "ollama-cloud/",
    "huggingface/",
    "google/",
    "alpaca-local/",
    "local/",
    "cline-pass/",
    "cline/",
)

# Leading vendor/org segments stripped after the provider prefix.
_ORG_PREFIXES = (
    "deepseek-ai/",
    "deepseek/",
    "qwen/",
    "z-ai/",
    "nvidia/",
    "meta/",
    "meta-models/",
    "moonshotai/",
    "thinkingmachines/",
    "prime-intellect/",
    "openai/",
    "anthropic/",
    "google/",
    "mistralai/",
    "recursive/",
    "poolside/",
)

# Trailing variant suffixes stripped from the end of a slug.
_VARIANT_SUFFIXES = (
    ":free",
    "-free",
    ":batch",
    ":tee",
    ":exacto",
    ":nitro",
    ":beta",
    ":extended",
    ":online",
    ":thinking",
)

# Date/snapshot suffixes stripped for family matching.
_FAMILY_SUFFIX_RE = re.compile(r"-(?:\d{4}|\d{8}|latest|preview)$")


def _strip_one_prefix(value: str, prefixes: tuple[str, ...]) -> str:
    for prefix in prefixes:
        if value.startswith(prefix):
            return value[len(prefix):]
    return value


def canonical_model_key(native_id: str) -> str:
    """Normalize a route's native_id to a comparable canonical model slug.

    Strips provider/org prefixes, leading ``~``, trailing variant suffixes, and
    normalizes ``:`` version tags (``deepseek-v4.1-flash:1214`` ->
    ``deepseek-v4.1-flash-1214``). The result is lowercased.
    """
    value = str(native_id or "").strip().lower()
    # Strip provider prefix (only once).
    value = _strip_one_prefix(value, _PROVIDER_PREFIXES)
    # Some ids nest provider/org (e.g. openrouter/deepseek/deepseek-v4.1-flash).
    # Strip a leading org prefix if present.
    value = _strip_one_prefix(value, _ORG_PREFIXES)
    # Leading ~ (e.g. ~google/gemini-helium-latest)
    while value.startswith("~"):
        value = value[1:]
    # If stripping ~ exposed another org prefix, strip it.
    value = _strip_one_prefix(value, _ORG_PREFIXES)
    # Strip leading @cf/<org>/ (Cloudflare Workers AI style) or generic @cf/...
    m = re.match(r"^@cf/[^/]+/(.+)$", value)
    if m:
        value = m.group(1)
    # Strip known org prefixes again (may appear after @cf/ or other nesting).
    value = _strip_one_prefix(value, _ORG_PREFIXES)
    # Strip trailing variant suffixes (possibly repeated).
    changed = True
    while changed:
        changed = False
        for suffix in _VARIANT_SUFFIXES:
            if value.endswith(suffix):
                value = value[: -len(suffix)]
                changed = True
    # Normalize : version tags to - (deepseek-v4.1-flash:1214 -> deepseek-v4.1-flash-1214)
    value = value.replace(":", "-")
    # Collapse accidental duplicate slashes/dashes from stripping.
    value = value.strip("/")
    return value


def family_model_key(canonical: str) -> str:
    """Strip trailing date/snapshot tags so family variants match.

    Examples: ``deepseek-v4.1-flash-1214`` -> ``deepseek-v4.1-flash``.
    """
    value = str(canonical or "")
    # Strip repeatedly for cases like -20250101-preview (unlikely) but be conservative.
    while True:
        new_value = _FAMILY_SUFFIX_RE.sub("", value)
        if new_value == value:
            return value
        value = new_value


def _to_int_or_none(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return int(round(number))


def parse_opencode_cost_microusd(cost: Any) -> dict[str, int | None]:
    """Parse an OpenCode cost field into micro-USD per 1M tokens.

    Handles OpenCode 2.x list shape ``[{"input": 0.02, "output": 0.15, "cache":
    {"read": 0.01, "write": 0}}]`` and dict shapes. Values are USD per 1M tokens.
    Returns dict with keys ``input``, ``output``, ``cache_read``, ``cache_write``.
    """
    out: dict[str, int | None] = {
        "input": None,
        "output": None,
        "cache_read": None,
        "cache_write": None,
    }
    row: dict[str, Any] | None = None
    if isinstance(cost, dict):
        row = cost
    elif isinstance(cost, list):
        for item in cost:
            if isinstance(item, dict):
                row = item
                break
    if row is None:
        return out

    def _usd_per_1m_to_microusd(val: Any) -> int | None:
        n = _to_int_or_none(val) if isinstance(val, int) else None
        if n is None:
            try:
                if val is None or isinstance(val, bool):
                    return None
                f = float(val)
            except (TypeError, ValueError):
                return None
            if not math.isfinite(f) or f < 0:
                return None
            return round(f * 1_000_000)
        # integer value given directly (already USD/1M number?) - treat as float path
        if n < 0:
            return None
        return int(round(float(val) * 1_000_000))

    out["input"] = _usd_per_1m_to_microusd(row.get("input"))
    out["output"] = _usd_per_1m_to_microusd(row.get("output"))
    cache = row.get("cache")
    if isinstance(cache, dict):
        out["cache_read"] = _usd_per_1m_to_microusd(cache.get("read"))
        out["cache_write"] = _usd_per_1m_to_microusd(cache.get("write"))
    return out


def parse_openrouter_price_microusd(value: Any) -> int | None:
    """Parse an OpenRouter pricing value (USD per 1 token) to micro-USD per 1M tokens.

    Treats negative, non-numeric, and sentinel values like ``"-1"`` as ``None``.
    """
    if value is None or isinstance(value, bool):
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f) or f < 0:
        return None
    # USD per token -> micro-USD per 1M tokens
    return round(f * 1_000_000_000_000)


def _route_price_present(route: dict[str, Any], key: str) -> bool:
    value = route.get(key)
    return isinstance(value, int) and not isinstance(value, bool)


def _is_paid_route(route: dict[str, Any]) -> bool:
    if route.get("tombstoned"):
        return False
    if route.get("free"):
        return False
    price_in = route.get("price_in_microusd")
    price_out = route.get("price_out_microusd")
    in_paid = isinstance(price_in, int) and not isinstance(price_in, bool) and price_in > 0
    out_paid = isinstance(price_out, int) and not isinstance(price_out, bool) and price_out > 0
    return in_paid or out_paid


def _is_free_route(route: dict[str, Any]) -> bool:
    return bool(route.get("free")) and not route.get("tombstoned")


def _is_specialty_tier(native_id: str) -> bool:
    lowered = str(native_id or "").lower()
    return lowered.endswith(":tee") or lowered.endswith(":batch")


def _blended_cost(rate: dict[str, Any]) -> int:
    # Simple blended cost for sorting: input + output (cache ignored for ranking).
    inp = rate.get("price_in_microusd")
    out = rate.get("price_out_microusd")
    inp_i = int(inp) if isinstance(inp, int) and not isinstance(inp, bool) else 0
    out_i = int(out) if isinstance(out, int) and not isinstance(out, bool) else 0
    return inp_i + out_i


def resolve_commercial_rates(native_id: str, routes: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Resolve commercial paid-rate equivalents for a model across providers.

    Matches by canonical key first ("exact"), then by family key ("family") when
    no exact paid match exists. Returns representative cheapest standard paid
    rate, min/median/max, and per-provider lists.
    """
    canonical = canonical_model_key(native_id)
    family = family_model_key(canonical)

    exact_matches = [r for r in routes if canonical_model_key(str(r.get("native_id") or "")) == canonical]
    family_matches = [
        r
        for r in routes
        if family_model_key(canonical_model_key(str(r.get("native_id") or ""))) == family
    ]

    paid_exact = [r for r in exact_matches if _is_paid_route(r)]
    paid_family = [r for r in family_matches if _is_paid_route(r)]

    if paid_exact:
        rate_kind = "exact"
        paid_source = paid_exact
        free_source = [r for r in exact_matches if _is_free_route(r)]
        match_scope = exact_matches
    elif paid_family:
        rate_kind = "family"
        paid_source = paid_family
        free_source = [r for r in family_matches if _is_free_route(r)]
        match_scope = family_matches
    else:
        # No paid match; still report free providers for the exact/family scope.
        if exact_matches:
            match_scope = exact_matches
            free_source = [r for r in exact_matches if _is_free_route(r)]
        else:
            match_scope = family_matches
            free_source = [r for r in family_matches if _is_free_route(r)]
        return {
            "canonical_key": canonical,
            "rate_kind": "unpriced",
            "representative": None,
            "min_rate": None,
            "median_rate": None,
            "max_rate": None,
            "paid_providers": [],
            "free_providers": [
                {
                    "provider_id": r.get("provider_id"),
                    "native_id": r.get("native_id"),
                    "route_id": r.get("id") or r.get("route_id"),
                }
                for r in free_source
            ],
        }

    # Exclude specialty tiers when standard paid tiers exist for the same provider.
    standard_paid = [r for r in paid_source if not _is_specialty_tier(str(r.get("native_id") or ""))]
    effective_paid = standard_paid if standard_paid else paid_source

    def _rate_dict(r: dict[str, Any]) -> dict[str, Any]:
        return {
            "provider_id": r.get("provider_id"),
            "native_id": r.get("native_id"),
            "route_id": r.get("id") or r.get("route_id"),
            "price_in_microusd": r.get("price_in_microusd"),
            "price_out_microusd": r.get("price_out_microusd"),
            "price_cache_read_microusd": r.get("price_cache_read_microusd"),
            "price_cache_write_microusd": r.get("price_cache_write_microusd"),
            "price_observed_at": r.get("price_observed_at"),
        }

    paid_rates = [_rate_dict(r) for r in effective_paid]
    paid_rates.sort(key=lambda item: (_blended_cost(item), str(item.get("provider_id") or ""), str(item.get("native_id") or "")))

    def _rate_value(rate: dict[str, Any]) -> dict[str, int | None]:
        return {
            "price_in_microusd": rate.get("price_in_microusd"),
            "price_out_microusd": rate.get("price_out_microusd"),
            "price_cache_read_microusd": rate.get("price_cache_read_microusd"),
            "price_cache_write_microusd": rate.get("price_cache_write_microusd"),
        }

    min_rate = _rate_value(paid_rates[0]) if paid_rates else None
    max_rate = _rate_value(paid_rates[-1]) if paid_rates else None
    median_rate = None
    if paid_rates:
        mid = len(paid_rates) // 2
        if len(paid_rates) % 2 == 1:
            median_rate = _rate_value(paid_rates[mid])
        else:
            # Average the two middle blended values into a synthetic rate using their
            # actual in/out from the lower-middle entry (deterministic) but report the
            # median in/out as the lower-middle's values. Better: compute numeric median.
            lo = paid_rates[mid - 1]
            hi = paid_rates[mid]
            median_rate = {
                "price_in_microusd": int(round(((lo.get("price_in_microusd") or 0) + (hi.get("price_in_microusd") or 0)) / 2)),
                "price_out_microusd": int(round(((lo.get("price_out_microusd") or 0) + (hi.get("price_out_microusd") or 0)) / 2)),
                "price_cache_read_microusd": (
                    int(round(((lo.get("price_cache_read_microusd") or 0) + (hi.get("price_cache_read_microusd") or 0)) / 2))
                    if (lo.get("price_cache_read_microusd") is not None or hi.get("price_cache_read_microusd") is not None)
                    else None
                ),
                "price_cache_write_microusd": (
                    int(round(((lo.get("price_cache_write_microusd") or 0) + (hi.get("price_cache_write_microusd") or 0)) / 2))
                    if (lo.get("price_cache_write_microusd") is not None or hi.get("price_cache_write_microusd") is not None)
                    else None
                ),
            }

    representative = paid_rates[0] if paid_rates else None

    # Free providers: from the same scope used for matching.
    free_providers = [
        {
            "provider_id": r.get("provider_id"),
            "native_id": r.get("native_id"),
            "route_id": r.get("id") or r.get("route_id"),
        }
        for r in match_scope
        if _is_free_route(r)
    ]
    # Deduplicate by route id while preserving order.
    seen: set[str] = set()
    deduped_free: list[dict[str, Any]] = []
    for item in free_providers:
        rid = str(item.get("route_id") or item.get("native_id") or "")
        if rid in seen:
            continue
        seen.add(rid)
        deduped_free.append(item)

    return {
        "canonical_key": canonical,
        "rate_kind": rate_kind,
        "representative": representative,
        "min_rate": min_rate,
        "median_rate": median_rate,
        "max_rate": max_rate,
        "paid_providers": paid_rates,
        "free_providers": deduped_free,
    }


def calculate_cost_microusd(tokens: dict[str, int], rate: dict[str, Any] | None) -> int | None:
    """Calculate commercial-equivalent cost in micro-USD.

    ``tokens`` keys: input, output, reasoning, cache_read, cache_write.
    ``rate`` prices are micro-USD per 1M tokens. Returns None if rate is None
    or total tokens == 0.
    """
    if rate is None:
        return None
    inp = int(tokens.get("input") or 0)
    out = int(tokens.get("output") or 0)
    reasoning = int(tokens.get("reasoning") or 0)
    cache_read = int(tokens.get("cache_read") or 0)
    cache_write = int(tokens.get("cache_write") or 0)
    total = inp + out + reasoning + cache_read + cache_write
    if total == 0:
        return None
    price_in = int(rate.get("price_in_microusd") or 0)
    price_out = int(rate.get("price_out_microusd") or 0)
    price_cache_read = int(rate.get("price_cache_read_microusd") or 0)
    price_cache_write = int(rate.get("price_cache_write_microusd") or 0)
    numer = (
        inp * price_in
        + (out + reasoning) * price_out
        + cache_read * price_cache_read
        + cache_write * price_cache_write
    )
    return round(numer / 1_000_000)


def extract_session_tokens(session_detail: dict[str, Any] | None) -> dict[str, int] | None:
    """Extract token counts from an OpenCode session detail response.

    Handles both ``{"data": {"tokens": ...}}`` and top-level ``{"tokens": ...}``.
    Returns None if missing.
    """
    if not isinstance(session_detail, dict):
        return None
    payload = session_detail.get("data")
    if not isinstance(payload, dict):
        payload = session_detail
    tokens = payload.get("tokens")
    if not isinstance(tokens, dict):
        # Some shapes may nest differently; be conservative.
        return None
    cache = tokens.get("cache") if isinstance(tokens.get("cache"), dict) else {}

    def _int(v: Any) -> int:
        try:
            if v is None or isinstance(v, bool):
                return 0
            return int(v)
        except (TypeError, ValueError):
            return 0

    result = {
        "input": _int(tokens.get("input")),
        "output": _int(tokens.get("output")),
        "reasoning": _int(tokens.get("reasoning")),
        "cache_read": _int(cache.get("read")),
        "cache_write": _int(cache.get("write")),
    }
    # If everything is zero and the tokens object was essentially empty, treat as None?
    # But a real zero-token session could exist; the brief says "Returns ... or None if missing".
    # We detected a tokens dict exists, so return it.
    return result
