"""Tests for data processor with caching and reporting - checkpoint tasks."""

import unittest
from calculator import add, subtract, multiply, divide


class TestDataProcessorCheckpoints(unittest.TestCase):
    """Checkpoint tests for data processor pipeline."""

    def test_cache_get_set(self):
        """Checkpoint 1: Cache get and set basic functionality."""
        from long_task_data_pipeline.src.utils.cache import Cache
        cache = Cache()
        cache.set("test_key", "test_value", ttl=3600)
        result = cache.get("test_key")
        self.assertEqual(result, "test_value")

    def test_cache_expires(self):
        """Checkpoint 1: Cache entry expires after TTL."""
        from long_task_data_pipeline.src.utils.cache import Cache
        cache = Cache()
        cache.set("exp_key", "exp_value", ttl=1)
        result = cache.get("exp_key")
        self.assertIsNone(result)

    def test_process_data_sum(self):
        """Checkpoint 2: process_data sum operation."""
        from long_task_data_pipeline.src.main.data_processor import process_data
        result = process_data([1, 2, 3], "sum")
        self.assertEqual(result, 6)

    def test_process_data_average(self):
        """Checkpoint 2: process_data average operation."""
        from long_task_data_pipeline.src.main.data_processor import process_data
        result = process_data([1, 2, 3], "average")
        self.assertEqual(result, 2.0)

    def test_report_add_entry(self):
        """Checkpoint 3: Report add_entry and get_report."""
        from long_task_data_pipeline.src.utils.report import Report
        report = Report()
        report.add_entry("test_op", 42)
        entries = report.get_report()
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["operation"], "test_op")
        self.assertEqual(entries[0]["result"], 42)

    def test_process_data_with_cache(self):
        """Checkpoint 4: process_data with caching enabled."""
        from long_task_data_pipeline.src.main.data_processor_with_features import process_data
        result = process_data([1, 2, 3], "sum")
        self.assertEqual(result, 6)

    def test_process_data_with_report(self):
        """Checkpoint 4: process_data with reporting."""
        from long_task_data_pipeline.src.main.data_processor_with_features import process_data
        result = process_data([1, 2, 3], "sum")
        self.assertEqual(result, 6)