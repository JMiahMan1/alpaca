"""Data processing module with caching and reporting integrated."""

from cache import Cache
from report import Report


_cache = None
_report = None


def _get_cache():
    """Lazy-initialize the cache."""
    global _cache
    if _cache is None:
        _cache = Cache()
    return _cache


def _get_report():
    """Lazy-initialize the report."""
    global _report
    if _report is None:
        _report = Report()
    return _report


def process_data(input_data, operation="sum", use_cache=True, use_report=True):
    """Process input data with caching and reporting.

    Args:
        input_data: List of numbers to process
        operation: Operation to perform ("sum", "average", "max", "min")
        use_cache: Whether to use caching (default True)
        use_report: Whether to use reporting (default True)

    Returns:
        The result of the operation
    """
    cache = _get_cache() if use_cache else None
    report = _get_report() if use_report else None

    # Check cache first
    cache_key = f"{operation}:{len(input_data)}"
    if cache:
        cached = cache.get(cache_key)
        if cached is not None:
            if report:
                report.add_entry(f"cache_hit:{operation}", cached)
            return cached

    # Process
    result = _process_data_raw(input_data, operation)

    # Cache the result
    if cache:
        cache.set(cache_key, result, ttl=3600)

    # Log to report
    if report:
        report.add_entry(f"{operation}:{len(input_data)}", result)

    return result


def _process_data_raw(input_data, operation):
    """Raw processing without caching/reporting."""
    if operation == "sum":
        return sum(input_data) if input_data else 0
    elif operation == "average":
        return sum(input_data) / len(input_data) if input_data else 0
    elif operation == "max":
        return max(input_data) if input_data else 0
    elif operation == "min":
        return min(input_data) if input_data else 0
    else:
        raise ValueError(f"Unknown operation: {operation}")