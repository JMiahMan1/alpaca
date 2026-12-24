import unittest

from math_utils import multiply_array, sum_array


class TestMathUtils(unittest.TestCase):
    def test_sum_array_basic(self):
        self.assertEqual(sum_array([1, 2, 3]), 6)

    def test_sum_array_single_element(self):
        self.assertEqual(sum_array([5]), 5)

    def test_sum_array_empty(self):
        self.assertEqual(sum_array([]), 0)

    def test_sum_array_negative(self):
        self.assertEqual(sum_array([-1, -2, -3]), -6)

    def test_sum_array_mixed(self):
        self.assertEqual(sum_array([-1, 2, -3, 4]), 2)

    def test_multiply_array_basic(self):
        self.assertEqual(multiply_array([2, 3, 4]), 24)

    def test_multiply_array_single_element(self):
        self.assertEqual(multiply_array([7]), 7)

    def test_multiply_array_with_zero(self):
        self.assertEqual(multiply_array([1, 0, 3]), 0)


if __name__ == "__main__":
    unittest.main()
