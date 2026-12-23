"""Cache module with simple in-memory storage."""

import time


class Cache:
    """Simple cache with TTL support."""

    def __init__(self):
        self._store = {}
        self._ttls = {}

    def get(self, key):
        """Get a value from the cache if not expired."""
        if key in self._store:
            if key in self._ttls and time.time() >= self._ttls[key]:
                # Expired
                del self._store[key]
                del self._ttls[key]
                return None
            return self._store[key]
        return None

    def set(self, key, value, ttl=3600):
        """Set a value in the cache with TL."""
        self._store[key] = value
        self._ttls[key] = time.time() + ttl

    def clear(self):
        """Clear the cache."""
        self._store = {}
        self._ttls = {}
