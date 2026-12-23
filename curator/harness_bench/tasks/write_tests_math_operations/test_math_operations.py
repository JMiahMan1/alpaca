import unittest

from math_operations import factorial, fibonacci, gcd, is_prime, lcm


class TestMathOperations(unittest.TestCase):
    # factorial tests (BUG: returns 0 for input 0)
    def test_factorial_basic(self):
        self.assertEqual(factorial(1), 1)
        self.assertEqual(factorial(5), 120)
        self.assertEqual(factorial(3), 6)

    def test_factorial_zero(self):
        # This test should FAIL on buggy version (returns 0)
        self.assertEqual(factorial(0), 1)

    def test_factorial_negative_raises(self):
        with self.assertRaises(ValueError):
            factorial(-1)
        with self.assertRaises(ValueError):
            factorial(-5)

    # gcd tests (BUG: negative numbers)
    def test_gcd_basic(self):
        self.assertEqual(gcd(48, 18), 6)
        self.assertEqual(gcd(17, 13), 1)
        self.assertEqual(gcd(100, 25), 25)

    def test_gcd_negative_numbers(self):
        # This test should FAIL on buggy version
        self.assertEqual(gcd(-48, 18), 6)
        self.assertEqual(gcd(48, -18), 6)
        self.assertEqual(gcd(-48, -18), 6)

    def test_gcd_with_zero(self):
        self.assertEqual(gcd(0, 5), 5)
        self.assertEqual(gcd(5, 0), 5)
        self.assertEqual(gcd(0, 0), 0)

    # lcm tests (BUG: divides instead of multiplies)
    def test_lcm_basic(self):
        self.assertEqual(lcm(12, 18), 36)
        self.assertEqual(lcm(7, 5), 35)
        self.assertEqual(lcm(10, 25), 50)

    def test_lcm_with_zero(self):
        self.assertEqual(lcm(0, 5), 0)
        self.assertEqual(lcm(5, 0), 0)

    def test_lcm_correct_formula(self):
        # This test should FAIL on buggy version (extra division)
        self.assertEqual(lcm(4, 6), 12)  # buggy would give 12/2=6
        self.assertEqual(lcm(8, 12), 24)

    # is_prime tests (BUG: returns True for 1)
    def test_is_prime_basic(self):
        self.assertTrue(is_prime(2))
        self.assertTrue(is_prime(3))
        self.assertTrue(is_prime(5))
        self.assertTrue(is_prime(7))
        self.assertTrue(is_prime(11))

    def test_is_prime_one_is_not_prime(self):
        # This test should FAIL on buggy version (returns True)
        self.assertFalse(is_prime(1))

    def test_is_prime_composite(self):
        self.assertFalse(is_prime(4))
        self.assertFalse(is_prime(9))
        self.assertFalse(is_prime(15))
        self.assertFalse(is_prime(25))

    def test_is_prime_negative_and_zero(self):
        self.assertFalse(is_prime(0))
        self.assertFalse(is_prime(-1))
        self.assertFalse(is_prime(-5))

    # fibonacci tests (BUG: off-by-one)
    def test_fibonacci_basic(self):
        self.assertEqual(fibonacci(0), 0)
        self.assertEqual(fibonacci(1), 1)
        self.assertEqual(fibonacci(2), 1)
        self.assertEqual(fibonacci(3), 2)
        self.assertEqual(fibonacci(4), 3)
        self.assertEqual(fibonacci(5), 5)
        self.assertEqual(fibonacci(6), 8)
        self.assertEqual(fibonacci(10), 55)

    def test_fibonacci_off_by_one_check(self):
        # This test should FAIL on buggy version (returns fib(n-1))
        self.assertEqual(fibonacci(5), 5)  # buggy would return 3 (fib(4))
        self.assertEqual(fibonacci(6), 8)  # buggy would return 5 (fib(5))


if __name__ == "__main__":
    unittest.main()
