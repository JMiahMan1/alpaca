"""Pure pricing and model-identity helpers for the curator.

All money is integer micro-USD per 1M tokens (the same unit as
``curator.policy.PAID_LAST_RESORT_PRICES``: $0.02/1M = 20_000,
$0.15/1M = 150_000). This module has no I/O and no store dependency.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from functools import lru_cache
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


@lru_cache(maxsize=16384)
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


@lru_cache(maxsize=16384)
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


# Words in a local file name that say how the file was packed, not which model it is.
_PACKING_RE = re.compile(
    r"^(?:gguf|ud|mtp|nl|latest|gpu|imatrix|i1|[iptx]?q\d+|[bf]?f(?:p)?(?:16|32)|bf16|nvfp4|fp8|int[48]|awq|gptq|mlx|[48]bit"
    r"|gsq|rco|edited|k|xs|s|m|l|xl|xxs|\d)$"
)
_LOCAL_PREFIXES = ("alpaca-local/", "local/", "local-server/")


@lru_cache(maxsize=16384)
def base_model_key(native_id: str) -> str:
    """The model a packed local file was made from, spelled so it compares with hosted names.

    ``alpaca-local/Qwen4-35B-A3B-UD-Q4_K_XL`` and ``openrouter/qwen/qwen4-35b-a3b`` give the same key.
    Only packing words after a quantization marker or a known tag are dropped, so ``qwen3.5-9b`` stays whole.
    """
    value = canonical_model_key(native_id).rsplit("/", 1)[-1].split("@", 1)[0]
    words = [w for w in re.split(r"[^a-z0-9]+", value) if w]
    while len(words) > 1 and _PACKING_RE.match(words[-1]):
        # A bare number or size letter is packing only when a quantization marker stands before it (q4_k_m, pq2_0).
        if re.match(r"^(?:k|xs|s|m|l|xl|xxs|\d)$", words[-1]):
            before = [w for w in words[-4:-1] if re.match(r"^[iptx]?q\d+$", w)]
            if not before:
                break
        words.pop()
    return "-".join(words)


_SIZE_WORD_RE = re.compile(r"^[ae]?\d+(?:x\d+)?b$")


@lru_cache(maxsize=16384)
def _name_and_size(native_id: str) -> tuple[str, str]:
    """A model's name without the maker and size words, and those size words (``30b-a3b``)."""
    words = base_model_key(native_id).split("-")
    size = [w for w in words if _SIZE_WORD_RE.match(w)]
    name = [w for w in words if w not in size]
    if len(name) > 1 and name[0] == "nvidia":
        name = name[1:]
    return "-".join(name), "-".join(size)


def same_model_other_name(one: str, other: str) -> bool:
    """One provider writes the size into the name and another does not.

    ``nemotron-3.5-lightning-30b-a3b`` is ``nemotron-3.5-lightning``; two names that both
    give a size are the same model only when the sizes agree.
    """
    if not is_local_model(one) and base_model_key(one) != re.sub(r"[^a-z0-9]+", "-", canonical_model_key(one).rsplit("/", 1)[-1]):
        return False  # a hosted name with a packing word is its own offer
    (name_a, size_a), (name_b, size_b) = _name_and_size(one), _name_and_size(other)
    return bool(name_a) and name_a == name_b and (size_a == size_b or not size_a or not size_b)


def is_local_model(native_id: str, routes: Sequence[dict[str, Any]] = ()) -> bool:
    """Whether the model runs on this household's own hardware."""
    if str(native_id or "").lower().startswith(_LOCAL_PREFIXES):
        return True
    return any(r.get("provider_id") == "local_proxy" and r.get("native_id") == native_id for r in routes)


def _to_int_or_none(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return round(number)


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
        return round(float(val) * 1_000_000)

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
    no exact paid match exists, then, for a local model, by the hosted model its
    file was made from ("base"). Returns representative cheapest standard paid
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

    # A local file is named after its packing (UD-Q4_K_XL), so look for the model it was made from.
    base_matches: list[dict[str, Any]] = []
    if not paid_exact and not paid_family and is_local_model(native_id, routes):
        base = base_model_key(native_id)
        base_matches = [r for r in routes if base_model_key(str(r.get("native_id") or "")) == base]
    paid_base = [r for r in base_matches if _is_paid_route(r)]
    if not paid_exact and not paid_family and not paid_base:
        family_matches = [r for r in routes if same_model_other_name(native_id, str(r.get("native_id") or ""))]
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
    elif paid_base:
        rate_kind = "base"
        paid_source = paid_base
        free_source = [r for r in base_matches if _is_free_route(r)]
        match_scope = base_matches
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
    # A local model is compared with the lowest price anyone charges, whatever the tier.
    effective_paid = standard_paid if standard_paid and rate_kind != "base" else paid_source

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
                "price_in_microusd": round(((lo.get("price_in_microusd") or 0) + (hi.get("price_in_microusd") or 0)) / 2),
                "price_out_microusd": round(((lo.get("price_out_microusd") or 0) + (hi.get("price_out_microusd") or 0)) / 2),
                "price_cache_read_microusd": (
                    round(((lo.get("price_cache_read_microusd") or 0) + (hi.get("price_cache_read_microusd") or 0)) / 2)
                    if (lo.get("price_cache_read_microusd") is not None or hi.get("price_cache_read_microusd") is not None)
                    else None
                ),
                "price_cache_write_microusd": (
                    round(((lo.get("price_cache_write_microusd") or 0) + (hi.get("price_cache_write_microusd") or 0)) / 2)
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
    # A provider that lists no price for text it has read before charges it like any
    # other text. Counted as free, it left out most of what an agent sends.
    price_cache_read = int(rate.get("price_cache_read_microusd") or price_in)
    price_cache_write = int(rate.get("price_cache_write_microusd") or price_in)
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
    cache_dict: dict[str, Any] = cache if isinstance(cache, dict) else {}

    def _int(v: Any) -> int:
        try:
            if v is None or isinstance(v, bool):
                return 0
            return int(v)
        except (TypeError, ValueError):
            return 0

    inp = _int(tokens.get("input"))
    out = _int(tokens.get("output"))
    reasoning = _int(tokens.get("reasoning"))
    cache_read = _int(cache_dict.get("read"))
    cache_write = _int(cache_dict.get("write"))
    result: dict[str, int] = {
        "input": inp,
        "output": out,
        "reasoning": reasoning,
        "cache_read": cache_read,
        "cache_write": cache_write,
        "total": inp + out + reasoning + cache_read + cache_write,
    }
    # If everything is zero and the tokens object was essentially empty, treat as None?
    # But a real zero-token session could exist; the brief says "Returns ... or None if missing".
    # We detected a tokens dict exists, so return it.
    return result


def _attempt_tokens_dict(attempt: dict[str, Any]) -> dict[str, int] | None:
    """Extract token dict from an attempt row, or None if no token fields are present."""
    has_any = any(
        attempt.get(k) is not None
        for k in ("tokens_in", "tokens_out", "tokens_reasoning", "tokens_cache_read", "tokens_cache_write")
    )
    if not has_any:
        return None
    inp = int(attempt.get("tokens_in") or 0)
    out = int(attempt.get("tokens_out") or 0)
    reasoning = int(attempt.get("tokens_reasoning") or 0)
    cache_read = int(attempt.get("tokens_cache_read") or 0)
    cache_write = int(attempt.get("tokens_cache_write") or 0)
    return {
        "input": inp,
        "output": out,
        "reasoning": reasoning,
        "cache_read": cache_read,
        "cache_write": cache_write,
        "total": inp + out + reasoning + cache_read + cache_write,
    }


def _count_order(attempt: dict[str, Any]) -> tuple[str, str]:
    """A run's total is read when it ends, and a stuck run can be closed after newer ones."""
    return (str(attempt.get("ended_at") or "9999"), str(attempt.get("started_at") or ""))


def _incremental_tokens_for_session(attempts: list[dict[str, Any]]) -> list[dict[str, int] | None]:
    """Compute incremental tokens for attempts sharing a session_id.

    For attempts with the same session_id, ordered by the time they ended, each attempt's
    incremental tokens = its cumulative tokens minus the highest cumulative tokens
    seen before it (per token type), floored at 0. If a cumulative value drops,
    the session was reset and the attempt's full tokens are counted.

    Attempts without a session_id are returned as-is (their full tokens).
    Returns a list aligned with the input attempts.
    """
    if not attempts:
        return []

    # Group by session_id
    by_session: dict[str | None, list[tuple[int, dict[str, Any]]]] = {}
    for idx, attempt in enumerate(attempts):
        sid = attempt.get("session_id")
        by_session.setdefault(sid, []).append((idx, attempt))

    results: list[dict[str, int] | None] = [None] * len(attempts)

    for sid, group in by_session.items():
        if sid is None:
            # No session_id: each attempt counts whole
            for idx, attempt in group:
                results[idx] = _attempt_tokens_dict(attempt)
            continue

        # Sort by the time the total was read
        group.sort(key=lambda item: _count_order(item[1]))

        # Track highest cumulative seen so far per token type
        highest: dict[str, int] = {"input": 0, "output": 0, "reasoning": 0, "cache_read": 0, "cache_write": 0, "total": 0}

        for idx, attempt in group:
            cumulative = _attempt_tokens_dict(attempt)
            if cumulative is None:
                results[idx] = None
                continue

            # Compute incremental: cumulative - highest, floored at 0
            # First, check if ANY token kind dropped (session reset)
            dropped = any(
                cumulative[key] < highest[key]
                for key in ("input", "output", "reasoning", "cache_read", "cache_write")
            )

            incremental = {}
            for key in ("input", "output", "reasoning", "cache_read", "cache_write"):
                cur = cumulative[key]
                prev_high = highest[key]
                inc = cur if dropped else (cur - prev_high)
                if inc < 0:
                    inc = 0
                incremental[key] = inc
                if dropped:
                    # Session reset: new baseline is this attempt's cumulative
                    highest[key] = cur
                else:
                    highest[key] = max(highest[key], cur)
            # Add total to incremental
            incremental["total"] = sum(incremental[k] for k in ("input", "output", "reasoning", "cache_read", "cache_write"))
            if dropped:
                highest["total"] = cumulative["total"]
            else:
                highest["total"] = max(highest["total"], cumulative["total"])

            results[idx] = incremental

    return results


def calculate_incremental_costs(
    attempts: list[dict[str, Any]],
    routes: list[dict[str, Any]],
    pricing_cache: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Calculate per-attempt incremental costs for a list of attempts.

    Args:
        attempts: List of attempt dicts with keys: id, session_id, started_at, route_id,
                  tokens_in, tokens_out, tokens_reasoning, tokens_cache_read, tokens_cache_write,
                  cost_microusd, estimated_cost_microusd, estimated_cost_source, estimated_rate_kind
        routes: List of route dicts from _route_rows_for_pricing() for pricing lookups
        pricing_cache: Optional cache for resolve_commercial_rates results, keyed by canonical model key.
                       If not provided, a new local cache is created. Pass a shared dict to reuse
                       across multiple calls (e.g., when enriching multiple jobs).

    Returns:
        List of dicts with keys: attempt_id, tokens (incremental), actual_cost_microusd,
        would_have_cost_microusd, rate_source, rate_kind, rate_per_1m
    """
    if not attempts:
        return []

    # Compute incremental tokens per session
    incremental_tokens = _incremental_tokens_for_session(attempts)

    # Build route_id -> native_id map
    route_native: dict[str, str] = {}
    for route in routes:
        route_native[str(route["id"])] = str(route["native_id"])

    # Cache for resolve_commercial_rates per canonical model key
    if pricing_cache is None:
        pricing_cache = {}

    # Compute incremental actual cost per session from cost_microusd field
    # Group by session_id
    by_session: dict[str | None, list[tuple[int, dict[str, Any]]]] = {}
    for idx, attempt in enumerate(attempts):
        sid = attempt.get("session_id")
        by_session.setdefault(sid, []).append((idx, attempt))

    incremental_actual_cost: dict[int, int] = {}  # attempt index -> incremental cost
    for sid, group in by_session.items():
        if sid is None:
            # No session_id: each attempt's cost is its own (not incremental)
            for idx, attempt in group:
                incremental_actual_cost[idx] = int(attempt.get("cost_microusd") or 0)
            continue
        # Sort by the time the total was read
        group.sort(key=lambda item: _count_order(item[1]))
        prev_cost = 0
        for idx, attempt in group:
            curr_cost = int(attempt.get("cost_microusd") or 0)
            inc = curr_cost - prev_cost
            if inc < 0:
                inc = 0  # session reset or data issue
            incremental_actual_cost[idx] = inc
            prev_cost = curr_cost

    results = []
    for idx, attempt in enumerate(attempts):
        tokens = incremental_tokens[idx]
        native_id = route_native.get(str(attempt.get("route_id") or ""))

        actual_cost_microusd = incremental_actual_cost.get(idx, 0)
        would_have_cost_microusd = None
        rate_source = None
        rate_kind = None
        rate_per_1m = None

        if tokens is not None:
            total = tokens["input"] + tokens["output"] + tokens["reasoning"] + tokens["cache_read"] + tokens["cache_write"]
            if total > 0 and native_id:
                # Use cached pricing for commercial rate (would-have cost)
                canonical = canonical_model_key(native_id)
                if canonical not in pricing_cache:
                    pricing_cache[canonical] = resolve_commercial_rates(native_id, routes)
                pricing = pricing_cache[canonical]
                # The lowest anyone charges for this very run: who is cheapest depends on
                # how much of it was text the model had read before.
                offers = pricing.get("paid_providers") or []
                representative = min(offers, key=lambda offer: calculate_cost_microusd(tokens, offer) or 0, default=None)
                if representative:
                    computed = calculate_cost_microusd(tokens, representative)
                    if computed is not None:
                        would_have_cost_microusd = computed
                    rep_native = str(representative.get("native_id") or "")
                    rep_prov = str(representative.get("provider_id") or "")
                    if rep_native and "/" in rep_native:
                        rate_source = rep_native
                    elif rep_prov and rep_native:
                        rate_source = f"{rep_prov}/{rep_native}"
                    else:
                        rate_source = rep_native or rep_prov or None
                    rate_kind = pricing.get("rate_kind")
                    rate_per_1m = {
                        "input": representative.get("price_in_microusd"),
                        "output": representative.get("price_out_microusd"),
                        "cache_read": representative.get("price_cache_read_microusd"),
                        "cache_write": representative.get("price_cache_write_microusd"),
                    }
                else:
                    rate_kind = pricing.get("rate_kind") or "unpriced"

        results.append({
            "attempt_id": attempt.get("id"),
            "attempt_number": attempt.get("attempt_number"),
            "session_id": attempt.get("session_id"),
            "model": native_id,
            "provider": (native_id.split("/", 1)[0] if native_id and "/" in native_id else None),
            "tokens": tokens,
            "actual_cost_microusd": actual_cost_microusd,
            "would_have_cost_microusd": would_have_cost_microusd,
            "rate_source": rate_source,
            "rate_kind": rate_kind,
            "rate_per_1m": rate_per_1m,
        })

    return results
