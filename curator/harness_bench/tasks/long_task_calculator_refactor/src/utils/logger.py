"""Logger module for tracking operations."""

class Logger:
    """Simple operation logger."""

    def __init__(self):
        self._log = []

    def log_operation(self, operation, result):
        """Log an operation and its result."""
        self._log.append((operation, result))

    def get_log(self):
        """Get a copy of the operation log."""
        return self._log.copy()

    def clear(self):
        """Clear the operation log."""
        self._log = []
