from datetime import datetime
from typing import Any, List


def process_data(data: List[int]) -> int:
    """Process a list of integers and return their sum."""
    return sum(data)


def transform_data(data: List[int], multiplier: int) -> List[int]:
    """Transform a list by multiplying each element."""
    return [x * multiplier for x in data]


def filter_data(data: List[int], threshold: int) -> List[int]:
    """Filter elements greater than threshold."""
    return [x for x in data if x > threshold]