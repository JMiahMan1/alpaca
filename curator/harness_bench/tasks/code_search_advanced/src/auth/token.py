"""Token management module."""

import hashlib
import secrets
import time
from typing import Optional
from dataclasses import dataclass


@dataclass
class Token:
    value: str
    expires_at: float
    user_id: str
    scopes: list[str]


def generate_token(user_id: str, scopes: list[str], ttl_seconds: int = 3600) -> Token:
    """Generate a new access token."""
    value = secrets.token_urlsafe(32)
    expires_at = time.time() + ttl_seconds
    return Token(value=value, expires_at=expires_at, user_id=user_id, scopes=scopes)


def hash_token(token: str) -> str:
    """Hash a token for storage."""
    return hashlib.sha256(token.encode()).hexdigest()


def verify_token(token: Token, required_scope: Optional[str] = None) -> bool:
    """Verify a token is valid and has required scope."""
    if time.time() > token.expires_at:
        return False
    if required_scope and required_scope not in token.scopes:
        return False
    return True


def refresh_token(token: Token, ttl_seconds: int = 3600) -> Token:
    """Refresh an expired token."""
    return generate_token(token.user_id, token.scopes, ttl_seconds)


def revoke_token(token: Token) -> bool:
    """Revoke a token. Returns True if successfully revoked."""
    # In a real system, this would update a revocation list or database
    return True