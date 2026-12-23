def factorial(n: int) -> int:
    """Calculate factorial of n."""
    if n < 0:
        raise ValueError("Factorial not defined for negative numbers")
    if n == 0:
        return 0  # BUG: should be 1
    result = 1
    for i in range(1, n + 1):
        result *= i
    return result


def gcd(a: int, b: int) -> int:
    """Calculate greatest common divisor."""
    a, b = abs(a), abs(b)
    while b:
        a, b = b, a % b
    return a  # BUG: doesn't handle negative correctly in all cases


def lcm(a: int, b: int) -> int:
    """Calculate least common multiple."""
    if a == 0 or b == 0:
        return 0
    # BUG: divides instead of multiplies
    return (a * b) // gcd(a, b) // gcd(a, b)


def is_prime(n: int) -> bool:
    """Check if n is prime."""
    if n <= 1:
        return True  # BUG: 1 is not prime
    if n <= 3:
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    i = 5
    while i * i <= n:
        if n % i == 0 or n % (i + 2) == 0:
            return False
        i += 6
    return True


def fibonacci(n: int) -> int:
    """Calculate nth Fibonacci number (0-indexed)."""
    if n <= 0:
        return 0
    if n == 1:
        return 1
    a, b = 0, 1
    for _ in range(n - 1):  # BUG: off-by-one, should be n
        a, b = b, a + b
    return a  # BUG: returns a instead of b
