import unittest

from data_processor import LogEntry, clear_log, filter_data, get_log, process_data, transform_data


class TestDataProcessor(unittest.TestCase):
    def setUp(self):
        clear_log()

    def test_process_data(self):
        result = process_data([1, 2, 3, 4])
        self.assertEqual(result, 10)

    def test_transform_data(self):
        result = transform_data([1, 2, 3], 2)
        self.assertEqual(result, [2, 4, 6])

    def test_filter_data(self):
        result = filter_data([1, 5, 3, 8, 2], 4)
        self.assertEqual(result, [5, 8])

    def test_log_entry_created(self):
        process_data([1, 2, 3])
        log = get_log()
        self.assertEqual(len(log), 1)
        entry = log[0]
        self.assertIsInstance(entry, LogEntry)
        self.assertEqual(entry.operation, "process_data")
        self.assertEqual(entry.input_data, [1, 2, 3])
        self.assertEqual(entry.result, 6)

    def test_multiple_operations_logged(self):
        process_data([1, 2])
        transform_data([3, 4], 2)
        filter_data([1, 5, 3], 2)
        log = get_log()
        self.assertEqual(len(log), 3)
        self.assertEqual(log[0].operation, "process_data")
        self.assertEqual(log[1].operation, "transform_data")
        self.assertEqual(log[2].operation, "filter_data")

    def test_clear_log(self):
        process_data([1, 2])
        clear_log()
        log = get_log()
        self.assertEqual(len(log), 0)

    def test_get_log_returns_copy(self):
        process_data([1, 2])
        log1 = get_log()
        log2 = get_log()
        self.assertIsNot(log1, log2)
        self.assertEqual(log1, log2)


if __name__ == "__main__":
    unittest.main()
