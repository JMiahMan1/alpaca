"""Cache module with TTL-supported in-memory storage."""

import time


class Cache:
    """Simple cache with TTL support."""

    def __init__(self):
        self._store = {}
        self._ttls = {}

    def get(self, key):
        """Get a value from the cache if not expired.

        Args:
            key: The cache key

        Returns:
            The cached value if present and not expired, None otherwise
        """
        if key in self._store:
            if time.time() < self._ttls.get(key, 0):
                return self._store[key]
            else:
                # Expired
                del self._store[key]
                if key in self._ttls:
                    del self._ttls[key]
        return None

    def set(self, key, value, ttl=3600):
        """Set a value in the cache with TTL (time-to-live in seconds).

        Args:
            key: The cache key
            value: The value to cache
            ttl: Time-to-live in seconds (default 3600)
        """
        self._store[key] = value
        self._ttls[key] = time.time() + ttl
