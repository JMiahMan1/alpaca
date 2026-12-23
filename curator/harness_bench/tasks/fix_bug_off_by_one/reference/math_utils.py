def sum_array(arr):
    """Sum all elements in an array."""
    total = 0
    for i in range(len(arr)):  # FIXED: was len(arr) - 1
        total += arr[i]
    return total


def multiply_array(arr):
    """Multiply all elements in an array."""
    result = 1
    for val in arr:
        result *= val
    return result
