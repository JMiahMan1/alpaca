

def process_data(data: list[int]) -> int:
    """Process a list of integers and return their sum."""
    return sum(data)


def transform_data(data: list[int], multiplier: int) -> list[int]:
    """Transform a list by multiplying each element."""
    return [x * multiplier for x in data]


def filter_data(data: list[int], threshold: int) -> list[int]:
    """Filter elements greater than threshold."""
    return [x for x in data if x > threshold]
