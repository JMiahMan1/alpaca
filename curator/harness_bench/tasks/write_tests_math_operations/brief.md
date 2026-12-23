# Write Tests to Catch Planted Bugs in Math Operations

You are given a math operations module with several functions. Some of these functions have deliberately planted bugs. Your task is to write comprehensive tests that catch these bugs.

## Files
- `math_operations.py` - Contains math functions (some have bugs)
- `test_math_operations.py` - Write your tests here

## Task
Write tests in `test_math_operations.py` that:
1. Test normal/expected behavior for each function
2. Test edge cases (zero, negative numbers, large numbers)
3. **Catch the planted bugs** - the tests should FAIL on the current buggy implementation

The bugs are:
- `factorial`: returns 0 for input 0 (should be 1)
- `gcd`: incorrect for negative numbers
- `lcm`: divides instead of multiplies
- `is_prime`: returns True for 1 (should be False)
- `fibonacci`: off-by-one, returns fib(n-1) instead of fib(n)

Your tests should be comprehensive enough to catch all these bugs. The test file will be run against both the buggy version and a fixed reference version - your tests must fail on the buggy version and pass on the fixed version.