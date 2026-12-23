"""User database module."""

from auth.token import Token


class UserDatabase:
    """Mock user database for token storage."""

    def __init__(self):
        self._tokens = {}

    def store_token(self, token: Token, user_id: str) -> None:
        """Store a token associated with a user."""
        self._tokens[user_id] = token

    def get_token(self, user_id: str) -> Optional[Token]:
        """Retrieve a token for a user."""
        return self._tokens.get(user_id)

    def list_users(self) -> list[str]:
        """List all users in the database."""
        return list(self._tokens.keys())