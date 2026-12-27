#!/bin/bash
# Ask the local vision model about an image, from any job folder.
# Stays in the caller's folder, so relative image paths and the check that an
# image belongs to the job work. -P keeps Python from loading a job's own copy
# of the curator package instead of the installed one.
set -e
HERE="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"
[ -f "$HERE/curator/look.py" ] || HERE=/app
export CURATOR_DB="${CURATOR_DB:-$HERE/data/curator/curator.db}"
export PYTHONPATH="$HERE"
exec python3 -P -m curator.look "$@"
