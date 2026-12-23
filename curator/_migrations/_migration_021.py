"""Migration 021: Add step tracking columns to the jobs table."""

def up(conn: sqlite3.Connection) -> None:
    """Add step and step_size columns to jobs table."""
    conn.executescript(
        """
        ALTER TABLE jobs ADD COLUMN step INTEGER NOT NULL DEFAULT 1;
        ALTER TABLE jobs ADD COLUMN step_size INTEGER NOT NULL DEFAULT 3;
        """
    )