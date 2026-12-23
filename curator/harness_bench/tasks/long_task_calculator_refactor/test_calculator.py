"""Tests for calculator module - checkpoint tasks."""

import os
import sys
import unittest

# Add the src/main directory to path so we can import from the task's own modules
src_main_path = os.path.join(os.path.dirname(__file__), 'src', 'main')
if src_main_path not in sys.path:
    sys.path.insert(0, src_main_path)


class TestCalculatorBasic(unittest.TestCase):
    """Basic calculator tests - checkpoint 1+."""

    def test_add(self):
        from calculator import add
        self.assertEqual(add(2, 3), 5)
        self.assertEqual(add(-1, 1), 0)
        self.assertEqual(add(0, 0), 0)

    def test_subtract(self):
        from calculator import subtract
        self.assertEqual(subtract(5, 3), 2)
        self.assertEqual(subtract(0, 5), -5)

    def test_multiply(self):
        from calculator import multiply
        self.assertEqual(multiply(3, 4), 12)
        self.assertEqual(multiply(-2, 3), -6)

    def test_divide(self):
        from calculator import divide
        self.assertEqual(divide(10, 2), 5)
        self.assertEqual(divide(7, 2), 3.5)
        with self.assertRaises(ValueError):
            divide(5, 0)


if __name__ == "__main__":
    unittest.main()
