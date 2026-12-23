"""User API module."""

from auth.token import Token, generate_token, hash_token, verify_token


def create_user_token(user_id: str, scopes: list[str] = None) -> Token:
    """Create an authentication token for a user."""
    if scopes is None:
        scopes = ["read"]
    return generate_token(user_id, scopes)


def validate_user_token(token_value: str, required_scope: str = None) -> bool:
    """Validate a token provided as a string."""
    # In a real system, we'd hash the token and look it up
    # For this exercise, we just check the format
    return len(token_value) > 0