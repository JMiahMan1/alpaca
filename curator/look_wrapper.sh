#!/bin/bash
# Wrapper script for curator look command.
# This script ensures the curator package is importable by running from the
# directory containing the curator package with look.py (either /app in the container
# or the repo root in development).

set -e

# Find the curator package directory that has look.py
CURATOR_DIR=""
if [ -f "/app/curator/look.py" ]; then
    CURATOR_DIR="/app"
elif [ -f "curator/look.py" ]; then
    CURATOR_DIR="$(pwd)"
elif [ -f "/app/data/curator/worktrees/alpaca-look-helper/curator/look.py" ]; then
    CURATOR_DIR="/app/data/curator/worktrees/alpaca-look-helper"
else
    echo "Error: curator look module not found" >&2
    exit 1
fi

cd "$CURATOR_DIR"

# Execute the curator look module
exec python -m curator.look "$@"
