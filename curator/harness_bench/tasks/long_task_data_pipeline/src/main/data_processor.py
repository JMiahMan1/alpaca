"""Data processing module with caching and reporting."""


def process_data(input_data, operation="sum"):
    """Process input data with the given operation.

    Args:
        input_data: List of numbers to process
        operation: Operation to perform ("sum", "average", "max", "min")

    Returns:
        The result of the operation
    """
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
