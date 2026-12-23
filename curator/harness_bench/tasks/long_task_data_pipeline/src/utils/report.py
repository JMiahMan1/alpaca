"""Report module for tracking operations."""

import time


class Report:
    """Simple operation report tracker."""

    def __init__(self):
        self._entries = []

    def add_entry(self, operation, result):
        """Add an entry to the report."""
        entry = {
            "operation": operation,
            "result": result,
            "timestamp": time.time()
        }
        self._entries.append(entry)

    def get_report(self):
        """Get a copy of the report entries."""
        return self._entries.copy()

    def clear(self):
        """Clear all report entries."""
        self._entries = []
