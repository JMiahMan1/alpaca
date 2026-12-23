from collections.abc import Sequence
from typing import Any

_cache = {}

def get_cached_rate(native_id: str, routes: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    # Since routes is large and changes per-batch, I will only cache if route object identity is the same.
    # Actually, let's just use the canonical key.
    from .pricing import canonical_model_key
    key = canonical_model_key(native_id)
    if _cache.get("routes_id") == id(routes):
        return _cache.get(key)
    return None

def set_cached_rate(native_id: str, routes: Sequence[dict[str, Any]], value: dict[str, Any]) -> None:
    from .pricing import canonical_model_key
    if _cache.get("routes_id") != id(routes):
        _cache.clear()
        _cache["routes_id"] = id(routes)
    key = canonical_model_key(native_id)
    _cache[key] = value
