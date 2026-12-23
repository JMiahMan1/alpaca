from dataclasses import dataclass
from datetime import datetime
from typing import Any, List


@dataclass
class LogEntry:
    timestamp: str
    operation: str
    input_data: Any
    result: Any


operation_log: List[LogEntry] = []


def _log_operation(operation: str, input_data: Any, result: Any) -> None:
    """Internal helper to log an operation."""
    entry = LogEntry(
        timestamp=datetime.now().isoformat(),
        operation=operation,
        input_data=input_data,
        result=result
    )
    operation_log.append(entry)


def process_data(data: List[int]) -> int:
    """Process a list of integers and return their sum."""
    result = sum(data)
    _log_operation("process_data", data, result)
    return result


def transform_data(data: List[int], multiplier: int) -> List[int]:
    """Transform a list by multiplying each element."""
    result = [x * multiplier for x in data]
    _log_operation("transform_data", {"data": data, "multiplier": multiplier}, result)
    return result


def filter_data(data: List[int], threshold: int) -> List[int]:
    """Filter elements greater than threshold."""
    result = [x for x in data if x > threshold]
    _log_operation("filter_data", {"data": data, "threshold": threshold}, result)
    return result


def get_log() -> List[LogEntry]:
    """Return a copy of the operation log."""
    return operation_log.copy()


def clear_log() -> None:
    """Clear the operation log."""
    operation_log.clear()