"""Route discovery and the merged catalog.

Discovery unions three sources and never loses an exact native model ID:

1. The native OpenCode catalog (``opencode api GET /api/model``), including
   providers reachable only through OpenCode.
2. Every configured adapter in ``online_providers.py``.
3. Local models: alpaca's own OpenAI-compatible proxy at
   ``127.0.0.1:11434`` ``/v1/models`` plus llama.cpp ``/api/tags`` and
   ``/props`` for live context, and the local engines.

A disappeared route is tombstoned, not deleted. Local routes are first-class:
always eligible when their engine is up, preferred for ``privacy: private``
work, and never sent off the box.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import math
import os
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .harness import HarnessClient
from .pricing import parse_opencode_cost_microusd, parse_openrouter_price_microusd
from .store import Store, utc_now_iso

PROXY_BASE_URL = os.environ.get("PROXY_URL", "http://127.0.0.1:11434")
LLAMA_SERVER_URL = os.environ.get("LLAMA_SERVER_URL", "http://127.0.0.1:8080")
PRISM_LLAMA_SERVER_URL = os.environ.get("PRISM_LLAMA_SERVER_URL", "http://127.0.0.1:8082")
VISION_LLAMA_SERVER_URL = os.environ.get("VISION_LLAMA_SERVER_URL", "http://127.0.0.1:8084")

# Native-ID prefix to (adapter, provider). The adapter is how the curator
# reaches the route; the provider is the account/quota grouping.
PROVIDER_BY_PREFIX: dict[str, tuple[str, str]] = {
    "opencode/": ("opencode_cli", "opencode"),
    "openrouter/": ("openrouter_api", "openrouter"),
    "nvidia/": ("nvidia_nim", "nvidia"),
    "google/": ("google_api", "google"),
    "orcarouter/": ("orcarouter_api", "orcarouter"),
    "cohere/": ("cohere_api", "cohere"),
    "cline-pass/": ("cline_pass_api", "cline_pass"),
    "cline/": ("cline_pass_api", "cline_pass"),
    "cloudflare-workers-ai/": ("cloudflare_api", "cloudflare"),
    "groq/": ("groq_api", "groq"),
    "huggingface/": ("huggingface_api", "huggingface"),
    "opencode_zen/": ("opencode_zen_api", "opencode_zen"),
}

LOCAL_ADAPTER = "local_proxy"
LOCAL_PROVIDER = "local_proxy"
LOCAL_OPENCODE_PROVIDER = "alpaca-local"
LOCAL_PRIVACY_CLASS = "local"
USER_AGENT = "Alpaca-Curator/0.1"


def _free_tier_accounts() -> frozenset[str]:
    """Account labels from CURATOR_FREE_TIER_ACCOUNTS that are eligible as free tier.

    Comma-separated list of account labels (e.g. "google,groq,cloudflare,huggingface").
    Read at call time so environment changes take effect on next discovery.
    """
    return frozenset(
        name.strip().lower()
        for name in os.environ.get("CURATOR_FREE_TIER_ACCOUNTS", "").split(",")
        if name.strip()
    )


@dataclass(frozen=True)
class DiscoveredRoute:
    """One way to reach one model, exactly as its provider names it."""

    adapter: str
    provider: str
    native_id: str
    free: bool
    access_type: str = "api"
    display_name: str = ""
    family: str = ""
    snapshot: str = ""
    context_tokens: int | None = None
    context_provenance: str = "unknown"
    output_tokens: int | None = None
    price_in_microusd: int | None = None
    price_out_microusd: int | None = None
    price_cache_read_microusd: int | None = None
    price_cache_write_microusd: int | None = None
    price_observed_at: str | None = None
    tool_support: bool = True
    vision: bool | None = None
    modalities: tuple[str, ...] = ("text",)
    privacy_class: str = "hosted"
    engine: str = ""
    card_json: str | None = None
    free_tier: bool = False
    max_request_tokens: int | None = None

    @property
    def is_local(self) -> bool:
        return self.privacy_class == LOCAL_PRIVACY_CLASS

    @property
    def route_id(self) -> str:
        """Stable opaque route ID: same adapter and native ID, same route."""
        digest = hashlib.sha1(f"{self.adapter}:{self.native_id}".encode()).hexdigest()[:16]
        return f"route_{digest}"


@dataclass
class HttpResponse:
    status: int
    body: str
    headers: dict[str, str] = field(default_factory=dict)


HttpGet = Callable[..., HttpResponse]


def urllib_http_get(url: str, headers: dict[str, str] | None = None, timeout: float = 20.0) -> HttpResponse:
    """Real HTTP GET with a descriptive User-Agent (section 12.2)."""
    import urllib.error
    import urllib.request

    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return HttpResponse(response.status, response.read().decode("utf-8", "replace"), dict(response.headers))
    except urllib.error.HTTPError as exc:  # a 4xx/5xx still carries headers and a body
        body = exc.read().decode("utf-8", "replace") if exc.fp is not None else ""
        return HttpResponse(exc.code, body, dict(exc.headers or {}))
    except Exception as exc:  # transport failure before a response
        return HttpResponse(0, str(exc), {})


def is_paid(native_id: str) -> bool:
    """The reference runner's paid test, kept exactly.

    Cline Pass is paid, a non-``:free`` OpenRouter route is paid, and every
    other provider route (OpenCode free, NIM free, Google free tier,
    OrcaRouter free, Cohere trial) is free.
    """
    if native_id.startswith(("cline-pass/", "cline/")):
        return True
    if native_id.startswith("openrouter/"):
        return ":free" not in native_id
    return False


def parse_native_id(native_id: str) -> tuple[str, str, str]:
    """Split a native ID into (adapter, provider, bare model id)."""
    for prefix, (adapter, provider) in PROVIDER_BY_PREFIX.items():
        if native_id.startswith(prefix):
            return adapter, provider, native_id[len(prefix) :]
    return "opencode_cli", "opencode", native_id


def route_from_native(
    native_id: str,
    *,
    context_tokens: int | None = None,
    context_provenance: str = "unknown",
    output_tokens: int | None = None,
    vision: bool | None = None,
    tool_support: bool = True,
    display_name: str = "",
    price_in_microusd: int | None = None,
    price_out_microusd: int | None = None,
    price_cache_read_microusd: int | None = None,
    price_cache_write_microusd: int | None = None,
    price_observed_at: str | None = None,
    family: str = "",
    snapshot: str = "",
    card_json: str | None = None,
    free_tier: bool | None = None,
    max_request_tokens: int | None = None,
) -> DiscoveredRoute:
    """Build a route from a bare native ID, inferring adapter and provider."""
    adapter, provider, bare = parse_native_id(native_id)
    free = not is_paid(native_id)
    if not family:
        family = bare.split(":")[0]
    if vision is None:
        # A VL/vision-looking native ID is the only signal a prefix gives us.
        lowered = native_id.lower()
        vision = "vision" in lowered or "vl" in lowered
    # Determine free_tier from provider if not explicitly set
    if free_tier is None:
        free_tier = provider.lower() in _free_tier_accounts()
    return DiscoveredRoute(
        adapter=adapter,
        provider=provider,
        native_id=native_id,
        free=free,
        display_name=display_name or native_id,
        family=family,
        snapshot=snapshot,
        context_tokens=context_tokens,
        context_provenance=context_provenance,
        output_tokens=output_tokens,
        price_in_microusd=price_in_microusd,
        price_out_microusd=price_out_microusd,
        price_cache_read_microusd=price_cache_read_microusd,
        price_cache_write_microusd=price_cache_write_microusd,
        price_observed_at=price_observed_at,
        tool_support=tool_support,
        vision=vision,
        privacy_class="hosted",
        card_json=card_json,
        free_tier=free_tier or False,
        max_request_tokens=max_request_tokens,
    )


# ---------------------------------------------------------------------- sources
@dataclass
class SourceReport:
    source: str
    count: int
    errors: list[str] = field(default_factory=list)
    observed_at: str = ""


def discover_opencode(
    client: HarnessClient, *, cwd: str, retry_delay: float = 5.0, sleep: Callable[[float], None] = time.sleep
) -> tuple[list[DiscoveredRoute], SourceReport]:
    """Every model the native OpenCode catalog exposes.

    The API read is buffered to a temp file inside the client; a pipe
    truncates the response. A freshly started OpenCode service can answer
    with an empty list while it loads its providers, so an empty answer is
    read once more after ``retry_delay`` seconds.
    """
    report = SourceReport(source="opencode", count=0, observed_at=utc_now_iso())
    routes: list[DiscoveredRoute] = []
    models = _model_entries(client.api_get("/api/model", cwd=cwd))
    if not models and retry_delay > 0:
        sleep(retry_delay)
        models = _model_entries(client.api_get("/api/model", cwd=cwd))
    for entry in models:
        route = _route_from_opencode_entry(entry)
        if route is not None:
            routes.append(route)
    report.count = len(routes)
    if not routes:
        report.errors.append("opencode api GET /api/model returned no models")
    return routes, report


#: OpenCode providers the curator never routes to, comma separated: the
#: household's own servers, which a background job must not load.
OPENCODE_SKIP_PROVIDERS = frozenset(
    name.strip() for name in os.environ.get("CURATOR_OPENCODE_SKIP_PROVIDERS", "").split(",") if name.strip()
)


def opencode_allow_private_providers() -> frozenset[str]:
    """OpenCode provider IDs explicitly allowed past the LAN/private guard.

    Comma separated in ``CURATOR_OPENCODE_ALLOW_PRIVATE_PROVIDERS``: entries
    are trimmed, lowercased for case-insensitive matching, and empty entries
    are ignored. Read at call time (not import time) so an environment change
    takes effect on the next discovery without reloading the module. Default
    empty, which keeps the default posture: every private/LAN OpenCode
    provider stays excluded.
    """
    return frozenset(
        name.strip().lower()
        for name in os.environ.get("CURATOR_OPENCODE_ALLOW_PRIVATE_PROVIDERS", "").split(",")
        if name.strip()
    )


def _points_at_the_lan(base_url: Any) -> bool:
    """True for a loopback, private or .local provider address.

    Those are machines on this network: this box's own engines come from local
    discovery (with the right privacy class), and from inside the container a
    loopback address is not the host anyway.
    """
    if not isinstance(base_url, str) or not base_url:
        return False
    host = (urlparse(base_url).hostname or "").lower()
    if host in ("localhost", "host.docker.internal") or host.endswith((".local", ".lan", ".internal")):
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    return address.is_private or address.is_loopback or address.is_link_local


def _route_from_opencode_entry(
    entry: dict[str, Any],
    skip_providers: frozenset[str] = OPENCODE_SKIP_PROVIDERS,
    allow_private_providers: frozenset[str] | None = None,
) -> DiscoveredRoute | None:
    """One catalog row as a route, for both OpenCode API shapes.

    OpenCode 1.x gives ``id`` as ``provider/model``. OpenCode 2.x gives the
    bare model in ``id`` (or ``modelID``) and the provider in ``providerID``,
    with ``limit``, ``capabilities`` and ``cost`` beside it. A 2.x row that
    reports a non-zero price is paid whatever its provider, so the free-only
    guard never lets a paid OpenCode model through as free.

    A provider whose baseURL points at the LAN (loopback, private, link-local,
    ``.local``/``.lan``/``.internal``, ``host.docker.internal``) is skipped by
    default: those are machines on this network. Only a provider explicitly
    listed in ``CURATOR_OPENCODE_ALLOW_PRIVATE_PROVIDERS`` (see
    :func:`opencode_allow_private_providers`) gets past that guard, and a
    skipped provider stays skipped even when it is also allowlisted.
    """
    if entry.get("enabled") is False:
        return None
    provider_id = str(entry.get("providerID") or "").strip()
    settings = entry.get("settings") if isinstance(entry.get("settings"), dict) else {}
    if provider_id in skip_providers:
        return None
    if _points_at_the_lan(settings.get("baseURL")):
        if allow_private_providers is None:
            allow_private_providers = opencode_allow_private_providers()
        if provider_id.lower() not in allow_private_providers:
            return None
    model_id = str(entry.get("modelID") or entry.get("id") or entry.get("name") or "").strip()
    if provider_id and model_id:
        native_id = f"{provider_id}/{model_id}"
    else:
        native_id = str(entry.get("id") or entry.get("name") or "").strip()
    if not native_id or "/" not in native_id:
        return None
    limit = entry.get("limit") if isinstance(entry.get("limit"), dict) else {}
    caps = entry.get("capabilities") if isinstance(entry.get("capabilities"), dict) else {}
    context = _int_or_none(limit.get("context") or entry.get("context") or entry.get("context_length"))
    output = _int_or_none(limit.get("output") or entry.get("output") or entry.get("max_output"))
    inputs = caps.get("input") if isinstance(caps.get("input"), list) else []
    lowered = native_id.lower()
    vision = bool("image" in inputs or entry.get("attachment") or "vision" in lowered or "vl" in lowered)
    tool_support = bool(caps.get("tools")) if "tools" in caps else bool(entry.get("tool_call", True))

    cost = entry.get("cost")
    parsed_cost = parse_opencode_cost_microusd(cost)
    price_observed_at = utc_now_iso() if cost is not None else None

    released_at = None
    time_info = entry.get("time")
    if isinstance(time_info, dict):
        released_at = time_info.get("released")
    elif isinstance(time_info, (int, float)):
        released_at = time_info
    card = {
        "name": str(entry.get("name") or native_id),
        "family": str(entry.get("family") or ""),
        "capabilities": caps,
        "variants": entry.get("variants"),
        "limit": limit,
        "context_tokens": context,
        "output_tokens": output,
        "released_at": released_at,
        "status": entry.get("status"),
        "source": "opencode",
    }
    card_json = json.dumps(card, sort_keys=True)

    # max_request_tokens from OpenCode limit.output or limit.max_output
    max_req_tokens = _int_or_none(limit.get("max_request_tokens") or entry.get("max_request_tokens"))

    route = route_from_native(
        native_id,
        context_tokens=context,
        context_provenance="reported" if context else "unknown",
        output_tokens=output,
        vision=vision,
        tool_support=tool_support,
        display_name=str(entry.get("name") or native_id),
        price_in_microusd=parsed_cost.get("input"),
        price_out_microusd=parsed_cost.get("output"),
        price_cache_read_microusd=parsed_cost.get("cache_read"),
        price_cache_write_microusd=parsed_cost.get("cache_write"),
        price_observed_at=price_observed_at,
        family=str(entry.get("family") or ""),
        card_json=card_json,
        max_request_tokens=max_req_tokens,
    )
    if route.free and _reports_a_price(cost):
        route = replace(route, free=False)
    return route


def _reports_a_price(cost: Any) -> bool:
    """True when an OpenCode cost field charges anything for input or output."""
    rows = cost if isinstance(cost, list) else [cost] if isinstance(cost, dict) else []
    for row in rows:
        if not isinstance(row, dict):
            continue
        for key in ("input", "output"):
            try:
                if float(row.get(key) or 0) > 0:
                    return True
            except (TypeError, ValueError):
                return True
    return False


def _model_entries(data: Any) -> list[dict[str, Any]]:
    if isinstance(data, dict):
        for key in ("data", "models", "body"):
            if isinstance(data.get(key), list):
                return [row for row in data[key] if isinstance(row, dict)]
        return []
    if isinstance(data, list):
        return [row for row in data if isinstance(row, dict)]
    return []


def _int_or_none(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _local_native_id(model_name: str) -> str:
    """The OpenCode-native reference for a local model: ``alpaca-local/<name>``.

    OpenCode 2.x rejects a bare model reference, so every local_proxy route is
    stored with this prefix. A name already carrying it is returned unchanged.
    """
    prefix = LOCAL_OPENCODE_PROVIDER + "/"
    if model_name.startswith(prefix):
        return model_name
    return prefix + model_name


def _strip_local_prefix(native_id: str) -> str:
    """Undo ``_local_native_id`` so the raw router model id is kept for display."""
    prefix = LOCAL_OPENCODE_PROVIDER + "/"
    return native_id[len(prefix):] if native_id.startswith(prefix) else native_id


def _register_ctx(per_model: dict[str, int], key: str, ctx: int) -> None:
    """Register n_ctx under a key and its normalized aliases.

    llama-server /models reports ids like 'Qwen4-35B-A3B-UD-Q4_K_XL--latest'
    while the proxy /v1/models reports 'Qwen4-35B-A3B-UD-Q4_K_XL', and
    'inkling-2-mini--nvfp4' vs 'inkling-2-mini:nvfp4'. Register the exact id,
    the id with a trailing '--latest' stripped, and '--' replaced with ':',
    plus lowercase fallbacks, so a model lookup by any shape finds its ctx.
    """
    if not key or ctx is None:
        return
    aliases: set[str] = {key}
    if key.endswith("--latest"):
        aliases.add(key[: -len("--latest")])
    aliases.add(key.replace("--", ":"))
    lowered = key.lower()
    if lowered != key:
        aliases.add(lowered)
        if lowered.endswith("--latest"):
            aliases.add(lowered[: -len("--latest")])
        aliases.add(lowered.replace("--", ":"))
    for alias in aliases:
        if alias:
            per_model[alias] = ctx


def _ctx_size_from_args(args: Any) -> int | None:
    """Find ``--ctx-size N`` in llama-server ``/models`` item args.

    Args arrive either as a dict (``{"ctx_size": 65536}``) or as a list of CLI
    tokens (``["--ctx-size", "65536", ...]``). Return None when not present.
    """
    if isinstance(args, dict):
        return _int_or_none(args.get("ctx_size") or args.get("ctx-size"))
    if isinstance(args, (list, tuple)):
        for index, token in enumerate(args):
            if str(token) == "--ctx-size" and index + 1 < len(args):
                return _int_or_none(args[index + 1])
    return None


def _engine_ctx(http_get: HttpGet, engine_url: str) -> tuple[dict[str, int], int | None]:
    """Per-model name->n_ctx from ``/models`` plus a global n_ctx fallback from ``/props``.

    llama.cpp's ``/models`` lists each loaded model with its ``id``/``alias`` and
    ``meta.n_ctx``. ``/props`` reports the single server-wide context, used only
    when a model is not listed in ``/models``. Never crashes on an unreachable
    engine.
    """
    per_model: dict[str, int] = {}
    try:
        response = http_get(engine_url.rstrip("/") + "/models", timeout=5.0)
    except Exception:
        response = None
    if response is not None and response.status == 200:
        try:
            payload = json.loads(response.body)
        except json.JSONDecodeError:
            payload = None
        items = payload.get("data") if isinstance(payload, dict) else payload
        if isinstance(items, list):
            for item in items:
                if not isinstance(item, dict):
                    continue
                meta = item.get("meta")
                ctx = _int_or_none(meta.get("n_ctx")) if isinstance(meta, dict) else None
                if ctx is None:
                    ctx = _int_or_none(item.get("n_ctx") or item.get("context_length"))
                if ctx is None:
                    args = item.get("status", {}).get("args") if isinstance(item.get("status"), dict) else None
                    ctx = _ctx_size_from_args(args)
                for key in (str(item.get("id") or "").strip(), str(item.get("alias") or "").strip()):
                    _register_ctx(per_model, key, ctx)
    global_ctx: int | None = None
    props = _engine_props(http_get, engine_url)
    if props is not None:
        args = props.get("args")
        ctx = None
        if isinstance(args, dict):
            ctx = _int_or_none(args.get("ctx_size"))
        if ctx is None:
            ctx = _int_or_none(props.get("n_ctx"))
        global_ctx = ctx
    return per_model, global_ctx


def discover_openrouter_public(
    http_get: HttpGet = urllib_http_get,
    *,
    url: str = "https://openrouter.ai/api/v1/models",
) -> tuple[list[DiscoveredRoute], SourceReport]:
    """Public OpenRouter model catalog (no API key). Failure-tolerant."""
    report = SourceReport(source="openrouter_public", count=0, observed_at=utc_now_iso())
    routes: list[DiscoveredRoute] = []
    try:
        response = http_get(url, timeout=20.0)
    except Exception as exc:
        report.errors.append(f"openrouter public fetch failed: {exc}")
        return routes, report
    if response.status != 200:
        report.errors.append(f"openrouter public returned {response.status}")
        return routes, report
    try:
        payload = json.loads(response.body)
    except json.JSONDecodeError as exc:
        report.errors.append(f"openrouter public was not JSON: {exc}")
        return routes, report
    data = payload.get("data")
    if not isinstance(data, list):
        report.errors.append("openrouter public payload missing data list")
        return routes, report
    for item in data:
        if not isinstance(item, dict):
            continue
        model_id = str(item.get("id") or "").strip()
        if not model_id:
            continue
        native_id = f"openrouter/{model_id}"
        pricing = item.get("pricing") if isinstance(item.get("pricing"), dict) else {}
        prompt = parse_openrouter_price_microusd(pricing.get("prompt"))
        completion = parse_openrouter_price_microusd(pricing.get("completion"))
        cache_read = parse_openrouter_price_microusd(pricing.get("input_cache_read"))
        cache_write = parse_openrouter_price_microusd(pricing.get("input_cache_write"))
        # Determine free: endswith :free or both prompt==0 and completion==0
        is_free = model_id.endswith(":free")
        if not is_free:
            prompt_val = _float_or_none(pricing.get("prompt"))
            completion_val = _float_or_none(pricing.get("completion"))
            if prompt_val == 0.0 and completion_val == 0.0:
                is_free = True
        top_provider = item.get("top_provider") if isinstance(item.get("top_provider"), dict) else {}
        context_tokens = _int_or_none(item.get("context_length") or item.get("context_tokens"))
        output_tokens = _int_or_none(top_provider.get("max_completion_tokens") or item.get("max_output_tokens"))
        architecture = item.get("architecture")
        supported_parameters = item.get("supported_parameters")
        created = item.get("created")
        card = {
            "name": str(item.get("name") or native_id),
            "description": item.get("description"),
            "context_tokens": context_tokens,
            "output_tokens": output_tokens,
            "architecture": architecture,
            "supported_parameters": supported_parameters,
            "created": created,
            "source": "openrouter",
        }
        route = route_from_native(
            native_id,
            context_tokens=context_tokens,
            context_provenance="reported" if context_tokens else "unknown",
            output_tokens=output_tokens,
            vision=_openrouter_vision(item),
            tool_support=True,
            display_name=str(item.get("name") or native_id),
            price_in_microusd=prompt,
            price_out_microusd=completion,
            price_cache_read_microusd=cache_read,
            price_cache_write_microusd=cache_write,
            price_observed_at=utc_now_iso() if pricing else None,
            family=str(model_id.split("/")[0] if "/" in model_id else model_id.split(":")[0]),
            card_json=json.dumps(card, sort_keys=True),
        )
        # route_from_native infers free from is_paid(native_id) which checks :free for openrouter.
        # Override when pricing says it's free (prompt==0 and completion==0).
        if is_free and not route.free:
            route = replace(route, free=True)
        elif not is_free and route.free:
            # endswith :free but pricing non-zero would be weird; trust is_paid? keep is_paid result.
            pass
        routes.append(route)
    report.count = len(routes)
    return routes, report


def _float_or_none(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return f


def _openrouter_vision(item: dict[str, Any]) -> bool | None:
    arch = item.get("architecture")
    if isinstance(arch, dict):
        modality = str(arch.get("modality") or "").lower()
        input_modalities = arch.get("input_modalities")
        if "image" in modality:
            return True
        if isinstance(input_modalities, list) and any(str(x).lower() == "image" for x in input_modalities):
            return True
    lowered = str(item.get("id") or "").lower()
    if "vision" in lowered or "vl" in lowered:
        return True
    return None


def discover_online_providers(
    provider_factory: Callable[[], Any] | None = None,
    *,
    query: str = "",
) -> tuple[list[DiscoveredRoute], SourceReport]:
    """Every configured adapter in ``online_providers.py``.

    ``provider_factory`` is injected so tests never construct the real
    provider object (and so a missing key cannot become a network call).
    """
    report = SourceReport(source="online_providers", count=0, observed_at=utc_now_iso())
    routes: list[DiscoveredRoute] = []
    if provider_factory is None:
        try:
            from online_providers import OnlineModelProvider

            provider_factory = OnlineModelProvider
        except Exception as exc:  # optional dependency, keep discovery alive
            report.errors.append(f"online_providers import failed: {exc}")
            return routes, report
    try:
        provider = provider_factory()
        models = provider.get_available_models()
    except Exception as exc:
        report.errors.append(f"online_providers discovery failed: {exc}")
        return routes, report
    for item in models or []:
        native_id = str(item.get("name") or "").strip()
        if not native_id:
            continue
        if query and query.lower() not in native_id.lower():
            continue
        context = _int_or_none(item.get("context_length"))
        max_req_tokens = _int_or_none(item.get("max_request_tokens"))
        routes.append(
            route_from_native(
                native_id,
                context_tokens=context,
                context_provenance="reported" if context else "unknown",
                vision="vision" in native_id.lower() or bool(item.get("supports_vision")),
                tool_support=bool(item.get("supports_tools", True)),
                display_name=str(item.get("description") or native_id),
                max_request_tokens=max_req_tokens,
            )
        )
    report.count = len(routes)
    return routes, report


def discover_local(
    http_get: HttpGet = urllib_http_get,
    *,
    proxy_base_url: str = PROXY_BASE_URL,
    engines: Sequence[tuple[str, str]] = (("main", LLAMA_SERVER_URL),),
) -> tuple[list[DiscoveredRoute], SourceReport]:
    """Local models from alpaca's own proxy and llama.cpp engines.

    Local routes carry the OpenCode-native reference ``alpaca-local/<model>``
    (the router model id keeps its ``--`` separator inside the name), per-model
    context from llama.cpp ``/models`` (matched by model id/alias) with a
    ``/props`` global context as the only fallback, and never go off the box.
    """
    report = SourceReport(source="local", count=0, observed_at=utc_now_iso())
    routes: list[DiscoveredRoute] = []
    response = http_get(proxy_base_url.rstrip("/") + "/v1/models", timeout=10.0)
    if response.status != 200:
        report.errors.append(f"proxy /v1/models returned {response.status}")
        return routes, report
    try:
        payload = json.loads(response.body)
    except json.JSONDecodeError as exc:
        report.errors.append(f"proxy /v1/models was not JSON: {exc}")
        return routes, report
    # Per-model context from each engine's /models, with a /props global
    # context as the only fallback (never one engine's ctx applied to all).
    first_engine = engines[0][0] if engines else ""
    per_model_ctx: dict[str, int] = {}
    global_ctx: int | None = None
    for _engine_name, engine_url in engines:
        model_map, engine_global = _engine_ctx(http_get, engine_url)
        per_model_ctx.update(model_map)
        if global_ctx is None:
            global_ctx = engine_global
    for item in payload.get("data") or []:
        model_name = str(item.get("id") or "").strip()
        if not model_name:
            continue
        # A picture model answers no text: it was asked to review code (Dec 2026).
        # One that does not say what it can do is taken as a text model.
        abilities = (item.get("alpaca") or {}).get("capabilities") or []
        if abilities and "completion" not in abilities:
            continue
        live_ctx = per_model_ctx.get(model_name)
        provenance = "measured" if live_ctx is not None else "unknown"
        if live_ctx is None:
            live_ctx = global_ctx
            provenance = "reported" if live_ctx is not None else "unknown"
        routes.append(
            DiscoveredRoute(
                adapter=LOCAL_ADAPTER,
                provider=LOCAL_PROVIDER,
                native_id=_local_native_id(model_name),
                free=True,
                access_type="local",
                display_name=str(item.get("id") or model_name),
                family=model_name.split("--")[0],
                snapshot="",
                context_tokens=live_ctx,
                context_provenance=provenance,
                tool_support=True,
                vision=False,
                modalities=("text",),
                privacy_class=LOCAL_PRIVACY_CLASS,
                engine=first_engine,
            )
        )
    report.count = len(routes)
    return routes, report


def _engine_props(http_get: HttpGet, engine_url: str) -> dict[str, Any] | None:
    response = http_get(engine_url.rstrip("/") + "/props", timeout=5.0)
    if response.status != 200:
        return None
    try:
        payload = json.loads(response.body)
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def discover_local_engines(
    http_get: HttpGet = urllib_http_get,
    *,
    engines: Sequence[tuple[str, str]] = (
        ("main", LLAMA_SERVER_URL),
        ("prism", PRISM_LLAMA_SERVER_URL),
        ("vision", VISION_LLAMA_SERVER_URL),
    ),
) -> dict[str, dict[str, Any]]:
    """Engine health: name to live llama.cpp props (empty when unreachable)."""
    health: dict[str, dict[str, Any]] = {}
    for engine_name, engine_url in engines:
        props = _engine_props(http_get, engine_url)
        if props is not None:
            health[engine_name] = props
    return health


# ---------------------------------------------------------------------- catalog
@dataclass
class RefreshReport:
    inserted: int = 0
    updated: int = 0
    tombstoned: int = 0
    routes: int = 0
    sources: list[SourceReport] = field(default_factory=list)
    observed_at: str = ""
    new_routes: list[str] = field(default_factory=list)
    new_free_routes: list[str] = field(default_factory=list)


class Catalog:
    """Merges discovery output into the store without losing a route."""

    def __init__(self, store: Store, clock: Callable[[], float] = time.time) -> None:
        self.store = store
        self.clock = clock

    def refresh(
        self,
        *,
        opencode_client: HarnessClient | None = None,
        opencode_cwd: str | None = None,
        online_provider_factory: Callable[[], Any] | None = None,
        http_get: HttpGet = urllib_http_get,
        engines: Sequence[tuple[str, str]] = (("main", LLAMA_SERVER_URL),),
        opencode_config_dir: str | Path | None = None,
        proxy_url: str | None = None,
        include_openrouter_public: bool = True,
    ) -> RefreshReport:
        rows: list[DiscoveredRoute] = []
        reports: list[SourceReport] = []
        if opencode_client is not None:
            routes, report = discover_opencode(opencode_client, cwd=opencode_cwd or os.getcwd())
            rows.extend(routes)
            reports.append(report)
        else:
            reports.append(SourceReport("opencode", 0, ["no harness client configured"]))
        routes, report = discover_online_providers(online_provider_factory)
        rows.extend(routes)
        reports.append(report)
        # OpenRouter public catalog: unauthenticated pricing/model-card source.
        # Skipped for hermetic/local-only refreshes.
        if include_openrouter_public:
            routes, report = discover_openrouter_public(http_get)
            rows.extend(routes)
            reports.append(report)
        local_routes, report = discover_local(http_get, engines=engines)
        rows.extend(local_routes)
        reports.append(report)
        # Best-effort self-heal: sync the OpenCode ``alpaca-local`` provider with
        # the freshly discovered local models (never crashes a refresh).
        if opencode_config_dir:
            try:
                from .opencode_setup import sync_local_provider

                sync_local_provider(
                    opencode_config_dir,
                    proxy_url=proxy_url or PROXY_BASE_URL,
                    models=local_routes,
                )
            except Exception:
                pass
        # A source that failed to answer this pass must not tombstone the
        # routes it owns: absence of evidence from a broken source is not
        # evidence of disappearance.
        failed = frozenset(item.source for item in reports if item.errors)
        counts = self.reconcile(rows, failed_sources=failed)
        return RefreshReport(
            inserted=counts["inserted"],
            updated=counts["updated"],
            tombstoned=counts["tombstoned"],
            routes=counts["routes"],
            sources=reports,
            observed_at=utc_now_iso(),
            new_routes=counts.get("new_routes", []),
            new_free_routes=counts.get("new_free_routes", []),
        )

    @staticmethod
    def _merge_routes(existing: DiscoveredRoute, incoming: DiscoveredRoute) -> DiscoveredRoute:
        """Merge two discoveries for the same route, preferring richer data.

        Non-null prices and card metadata win; a richer description/display name
        wins; context wins when one side is unknown.
        """
        def pick(a: Any, b: Any) -> Any:
            return b if b is not None else a
        def pick_text(a: str, b: str) -> str:
            return b if len(b or "") > len(a or "") else a
        # Prefer a non-unknown context provenance.
        if incoming.context_provenance != "unknown" and existing.context_provenance == "unknown":
            context_tokens = incoming.context_tokens
            context_provenance = incoming.context_provenance
        else:
            context_tokens = existing.context_tokens if existing.context_tokens is not None else incoming.context_tokens
            context_provenance = existing.context_provenance if existing.context_provenance != "unknown" else incoming.context_provenance
        card_json = existing.card_json
        if incoming.card_json:
            if not existing.card_json:
                card_json = incoming.card_json
            else:
                # Merge card json: prefer non-null/non-empty values from incoming.
                try:
                    old_card = json.loads(existing.card_json)
                    new_card = json.loads(incoming.card_json)
                    if isinstance(old_card, dict) and isinstance(new_card, dict):
                        merged_card = dict(old_card)
                        for k, v in new_card.items():
                            if v is None or v == "" or v == []:
                                continue
                            if k not in merged_card or merged_card[k] in (None, "", []):
                                merged_card[k] = v
                            elif k == "description":
                                merged_card[k] = pick_text(str(merged_card.get(k) or ""), str(v))
                            elif k == "name" and not merged_card.get("name"):
                                merged_card[k] = v
                        card_json = json.dumps(merged_card, sort_keys=True)
                    else:
                        card_json = incoming.card_json
                except Exception:
                    card_json = incoming.card_json or existing.card_json
        # Free if either says free? No: trust explicit pricing/free signal.
        # If incoming reports an explicit price, it may flip free-ness; prefer incoming's free when it has price info.
        free = existing.free
        incoming_has_price = any(
            v is not None for v in (
                incoming.price_in_microusd, incoming.price_out_microusd,
                incoming.price_cache_read_microusd, incoming.price_cache_write_microusd,
            )
        )
        if incoming_has_price or incoming.free != existing.free:
            # Prefer incoming's free determination when it carries fresh info.
            free = incoming.free
        # free_tier: recompute from current CURATOR_FREE_TIER_ACCOUNTS, not merged.
        # If the provider is no longer in the free tier accounts list, free_tier becomes False.
        free_tier = incoming.provider.lower() in _free_tier_accounts()
        # max_request_tokens: prefer non-None value
        max_request_tokens = pick(existing.max_request_tokens, incoming.max_request_tokens)
        return replace(
            existing,
            display_name=pick_text(existing.display_name, incoming.display_name),
            family=existing.family or incoming.family,
            snapshot=existing.snapshot or incoming.snapshot,
            context_tokens=context_tokens,
            context_provenance=context_provenance,
            output_tokens=pick(existing.output_tokens, incoming.output_tokens),
            price_in_microusd=pick(existing.price_in_microusd, incoming.price_in_microusd),
            price_out_microusd=pick(existing.price_out_microusd, incoming.price_out_microusd),
            price_cache_read_microusd=pick(existing.price_cache_read_microusd, incoming.price_cache_read_microusd),
            price_cache_write_microusd=pick(existing.price_cache_write_microusd, incoming.price_cache_write_microusd),
            price_observed_at=pick(existing.price_observed_at, incoming.price_observed_at),
            tool_support=existing.tool_support or incoming.tool_support,
            vision=existing.vision if existing.vision is not None else incoming.vision,
            modalities=existing.modalities if len(existing.modalities) > len(incoming.modalities) else incoming.modalities,
            card_json=card_json,
            free=free,
            free_tier=free_tier,
            max_request_tokens=max_request_tokens,
        )

    def reconcile(
        self,
        rows: Iterable[DiscoveredRoute],
        now: str | None = None,
        failed_sources: frozenset[str] | None = None,
    ) -> dict[str, int]:
        """Upsert every discovered route and tombstone the disappeared ones.

        Rows are keyed by ``(provider_id, native_id)``: a union never loses an
        exact native ID, and a route that stops being discovered is tombstoned
        so historical scores and job evidence stay reproducible. Routes owned
        by a source listed in ``failed_sources`` are exempt: that source did
        not answer, so its absence proves nothing.
        """
        stamp = now or utc_now_iso()
        merged: dict[str, DiscoveredRoute] = {}
        for row in rows:
            existing = merged.get(row.route_id)
            if existing is None:
                merged[row.route_id] = row
            else:
                merged[row.route_id] = self._merge_routes(existing, row)
        inserted = updated = 0
        seen: set[str] = set()
        new_routes: list[str] = []
        new_free_routes: list[str] = []
        with self.store.transaction() as conn:
            for route in merged.values():
                seen.add(route.route_id)
                existing = conn.execute(
                    "SELECT id, free FROM routes WHERE provider_id=? AND native_id=?",
                    (route.provider, route.native_id),
                ).fetchone()
                provider_id = self._upsert_provider(conn, route, stamp)
                model_id = self._upsert_model(conn, route, stamp)
                if existing is None:
                    conn.execute(
                        "INSERT INTO routes (id, provider_id, model_id, native_id, display_name, access_type, free,"
                        " price_in_microusd, price_out_microusd, price_cache_read_microusd, price_cache_write_microusd,"
                        " price_observed_at, quota_group, concurrency_group,"
                        " privacy_class, context_tokens, context_provenance, tool_support, vision, modalities_json,"
                        " card_json, free_tier, max_request_tokens, enabled, tombstoned, first_seen_at, last_seen_at)"
                        " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,1,0,?,?)",
                        (
                            route.route_id,
                            provider_id,
                            model_id,
                            route.native_id,
                            route.display_name,
                            route.access_type,
                            int(route.free),
                            route.price_in_microusd,
                            route.price_out_microusd,
                            route.price_cache_read_microusd,
                            route.price_cache_write_microusd,
                            route.price_observed_at,
                            quota_group(route),
                            concurrency_group(route),
                            route.privacy_class,
                            route.context_tokens,
                            route.context_provenance,
                            int(route.tool_support),
                            int(route.vision) if route.vision is not None else 0,
                            json.dumps(list(route.modalities)),
                            route.card_json,
                            int(route.free_tier),
                            route.max_request_tokens,
                            stamp,
                            stamp,
                        ),
                    )
                    inserted += 1
                    new_routes.append(route.native_id)
                    if route.free:
                        new_free_routes.append(route.native_id)
                else:
                    was_free = bool(existing["free"])
                    # Known values survive a discovery that reports less: a
                    # source that does not price a model does not un-price it,
                    # and an unknown context never erases a measured one.
                    # An explicit price (including 0) updates stored prices.
                    conn.execute(
                        "UPDATE routes SET model_id=?, display_name=COALESCE(NULLIF(?, ''), display_name),"
                        " access_type=?, free=?,"
                        " price_in_microusd=CASE WHEN ? IS NOT NULL THEN ? ELSE price_in_microusd END,"
                        " price_out_microusd=CASE WHEN ? IS NOT NULL THEN ? ELSE price_out_microusd END,"
                        " price_cache_read_microusd=CASE WHEN ? IS NOT NULL THEN ? ELSE price_cache_read_microusd END,"
                        " price_cache_write_microusd=CASE WHEN ? IS NOT NULL THEN ? ELSE price_cache_write_microusd END,"
                        " price_observed_at=COALESCE(?, price_observed_at), quota_group=?, concurrency_group=?,"
                        " privacy_class=?, context_tokens=COALESCE(?, context_tokens),"
                        " context_provenance=CASE WHEN ? = 'unknown' THEN context_provenance ELSE ? END,"
                        " tool_support=?, vision=COALESCE(?, vision), modalities_json=COALESCE(?, modalities_json),"
                        " card_json=COALESCE(?, card_json), free_tier=?, max_request_tokens=?,"
                        " tombstoned=0, last_seen_at=? WHERE id=?",
                        (
                            model_id,
                            route.display_name,
                            route.access_type,
                            int(route.free),
                            route.price_in_microusd, route.price_in_microusd,
                            route.price_out_microusd, route.price_out_microusd,
                            route.price_cache_read_microusd, route.price_cache_read_microusd,
                            route.price_cache_write_microusd, route.price_cache_write_microusd,
                            route.price_observed_at,
                            quota_group(route),
                            concurrency_group(route),
                            route.privacy_class,
                            route.context_tokens,
                            route.context_provenance,
                            route.context_provenance,
                            int(route.tool_support),
                            int(route.vision) if route.vision is not None else None,
                            json.dumps(list(route.modalities)),
                            route.card_json,
                            int(route.free_tier),
                            route.max_request_tokens,
                            stamp,
                            existing["id"],
                        ),
                    )
                    updated += 1
                    if route.free and not was_free:
                        new_free_routes.append(route.native_id)
            tombstoned = 0
            # Prefixed local model names discovered this pass, used to tombstone
            # any stale bare local_proxy route (no ``alpaca-local/`` prefix) that
            # a superseding prefixed twin replaces, so a broken bare reference can
            # never be selected again.
            discovered_local_names = {
                _strip_local_prefix(route.native_id) for route in merged.values() if route.is_local
            }
            live_rows = conn.execute(
                "SELECT r.id AS id, r.native_id AS native_id, p.adapter AS adapter FROM routes r"
                " JOIN providers p ON p.id=r.provider_id WHERE r.tombstoned=0"
            ).fetchall()
            for row in live_rows:
                if row["id"] in seen:
                    continue
                if failed_sources and _source_for_adapter(str(row["adapter"] or "")) in failed_sources:
                    continue
                native_id = str(row["native_id"] or "")
                prefix = LOCAL_OPENCODE_PROVIDER + "/"
                if (
                    native_id
                    and not native_id.startswith(prefix)
                    and _strip_local_prefix(native_id) in discovered_local_names
                    and (_local_native_id(native_id) in seen)
                ):
                    # Superseded by the alpaca-local/ prefixed twin discovered this pass.
                    conn.execute(
                        "UPDATE routes SET tombstoned=1, last_seen_at=? WHERE id=?", (stamp, row["id"])
                    )
                    tombstoned += 1
                    continue
                conn.execute(
                    "UPDATE routes SET tombstoned=1, last_seen_at=? WHERE id=?", (stamp, row["id"])
                )
                tombstoned += 1
        return {
            "inserted": inserted,
            "updated": updated,
            "tombstoned": tombstoned,
            "routes": len(merged),
            "new_routes": new_routes,
            "new_free_routes": new_free_routes,
        }

    def _upsert_provider(self, conn: Any, route: DiscoveredRoute, stamp: str) -> str:
        existing = conn.execute("SELECT id FROM providers WHERE id=?", (route.provider,)).fetchone()
        privacy = LOCAL_PRIVACY_CLASS if route.is_local else "hosted"
        if existing is None:
            conn.execute(
                "INSERT INTO providers (id, adapter, account_group, enabled, privacy_class, config_version, created_at)"
                " VALUES (?,?,?,1,?,1,?)",
                (route.provider, route.adapter, f"account:{route.provider}", privacy, stamp),
            )
        else:
            # A provider discovered again under a different adapter or privacy
            # class is recorded as discovered now, not as it was first seen.
            conn.execute(
                "UPDATE providers SET adapter=?, privacy_class=? WHERE id=?",
                (route.adapter, privacy, route.provider),
            )
        return route.provider

    def _upsert_model(self, conn: Any, route: DiscoveredRoute, stamp: str) -> str:
        model_id = f"model_{hashlib.sha1(route.native_id.encode()).hexdigest()[:16]}"
        existing = conn.execute("SELECT id FROM models WHERE id=?", (model_id,)).fetchone()
        if existing is None:
            conn.execute(
                "INSERT INTO models (id, family, snapshot, modalities_json, context_tokens, output_tokens,"
                " provenance_json, created_at) VALUES (?,?,?,?,?,?,?,?)",
                (
                    model_id,
                    route.family,
                    route.snapshot,
                    json.dumps(list(route.modalities)),
                    route.context_tokens,
                    route.output_tokens,
                    json.dumps({"context": route.context_provenance}),
                    stamp,
                ),
            )
        else:
            # A discovery that knows more refreshes the model row; one that
            # knows less (empty family, no context, unknown provenance) does
            # not erase what was known.
            conn.execute(
                "UPDATE models SET family=COALESCE(NULLIF(?, ''), family),"
                " snapshot=COALESCE(NULLIF(?, ''), snapshot), modalities_json=COALESCE(?, modalities_json),"
                " context_tokens=COALESCE(?, context_tokens), output_tokens=COALESCE(?, output_tokens),"
                " provenance_json=CASE WHEN ? = 'unknown' THEN provenance_json ELSE ? END WHERE id=?",
                (
                    route.family,
                    route.snapshot,
                    json.dumps(list(route.modalities)) if route.modalities else None,
                    route.context_tokens,
                    route.output_tokens,
                    route.context_provenance,
                    route.context_provenance,
                    model_id,
                ),
            )
        return model_id

    def routes(self, include_tombstoned: bool = False) -> list[dict[str, Any]]:
        sql = (
            "SELECT r.*, p.adapter, p.account_group, m.family, m.snapshot AS model_snapshot, m.output_tokens,"
            " m.provenance_json FROM routes r JOIN providers p ON p.id=r.provider_id"
            " JOIN models m ON m.id=r.model_id"
        )
        if not include_tombstoned:
            sql += " WHERE r.tombstoned=0"
        return self.store.fetchall(sql + " ORDER BY r.native_id")


def _source_for_adapter(adapter: str) -> str:
    """The discovery source that owns routes reached through an adapter.

    A failed source must not tombstone the routes it owns, and a route row
    knows its source through its provider's adapter.
    """
    if adapter == LOCAL_ADAPTER:
        return "local"
    if adapter == "opencode_cli":
        return "opencode"
    return "online_providers"


#: Providers reached through the OpenCode harness that bill their own account.
#: One of them running out says nothing about the others.
OPENCODE_SEPARATE_ACCOUNTS = frozenset({"freepi", "duckai", "ollama-cloud"})


def quota_group(route: DiscoveredRoute) -> str:
    """Account/quota grouping a route shares with its siblings (section 3.3)."""
    if route.is_local:
        return "local:single-gpu"
    if route.provider == "opencode" and "/" in route.native_id:
        prefix = route.native_id.split("/", 1)[0]
        if prefix in OPENCODE_SEPARATE_ACCOUNTS:
            return f"quota:{prefix}"
    return f"quota:{route.provider}"


def concurrency_group(route: DiscoveredRoute) -> str:
    """Concurrency/lease grouping. NVIDIA NIM models share one account."""
    if route.is_local:
        return "local:single-gpu"
    if route.provider == "nvidia":
        return "account:nvidia"
    if route.provider == "openrouter":
        return "account:openrouter-free-daily" if route.free else "account:openrouter-paid"
    if route.provider == "opencode" and "/" in route.native_id:
        prefix = route.native_id.split("/", 1)[0]
        if prefix in OPENCODE_SEPARATE_ACCOUNTS:
            return f"account:{prefix}"
    return f"account:{route.provider}"


def tombstone_all(store: Store, except_ids: Iterable[str] = ()) -> int:
    """Tombstone every route not in the keep set (used by discovery failures)."""
    keep = set(except_ids)
    rows = store.fetchall("SELECT id FROM routes WHERE tombstoned=0")
    return _tombstone(store, [row["id"] for row in rows if row["id"] not in keep])


def _tombstone(store: Store, ids: Sequence[str]) -> int:
    if not ids:
        return 0
    stamp = utc_now_iso()
    with store.transaction() as conn:
        conn.executemany(
            "UPDATE routes SET tombstoned=1, last_seen_at=? WHERE id=?",
            [(stamp, route_id) for route_id in ids],
        )
    return len(ids)


def with_updates(route: DiscoveredRoute, **changes: Any) -> DiscoveredRoute:
    """Copy-on-write helper for callers that enrich a discovered route."""
    return replace(route, **changes)
