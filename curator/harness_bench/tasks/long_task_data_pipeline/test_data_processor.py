"""Tests for data processor with caching and reporting - checkpoint tasks."""

import os
import sys
import unittest

# Add the src and src/utils directories to path so we can import from the task's own modules
src_path = os.path.join(os.path.dirname(__file__), 'src')
utils_path = os.path.join(os.path.dirname(__file__), 'src', 'utils')
if src_path not in sys.path:
    sys.path.insert(0, src_path)
if utils_path not in sys.path:
    sys.path.insert(0, utils_path)


class TestDataProcessorCheckpoints(unittest.TestCase):
    """Checkpoint tests for data processor pipeline."""

    def test_cache_get_set(self):
        """Checkpoint 1: Cache get and set basic functionality."""
        from utils.cache import Cache
        cache = Cache()
        cache.set("test_key", "test_value", ttl=3600)
        result = cache.get("test_key")
        self.assertEqual(result, "test_value")

    def test_cache_expires(self):
        """Checkpoint 1: Cache entry expires after TTL."""
        from utils.cache import Cache
        cache = Cache()
        cache.set("exp_key", "exp_value", ttl=0)
        result = cache.get("exp_key")
        self.assertIsNone(result)

    def test_process_data_sum(self):
        """Checkpoint 2: process_data sum operation."""
        from main.data_processor import process_data
        result = process_data([1, 2, 3], "sum")
        self.assertEqual(result, 6)

    def test_process_data_average(self):
        """Checkpoint 2: process_data average operation."""
        from main.data_processor import process_data
        result = process_data([1, 2, 3], "average")
        self.assertEqual(result, 2.0)

    def test_report_add_entry(self):
        """Checkpoint 3: Report add_entry and get_report."""
        from utils.report import Report
        report = Report()
        report.add_entry("test_op", 42)
        entries = report.get_report()
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["operation"], "test_op")
        self.assertEqual(entries[0]["result"], 42)

    def test_process_data_with_cache(self):
        """Checkpoint 4: process_data with caching enabled."""
        from main.data_processor_with_features import process_data
        result = process_data([1, 2, 3], "sum")
        self.assertEqual(result, 6)

    def test_process_data_with_report(self):
        """Checkpoint 4: process_data with reporting."""
        from main.data_processor_with_features import process_data
        result = process_data([1, 2, 3], "sum")
        self.assertEqual(result, 6)
