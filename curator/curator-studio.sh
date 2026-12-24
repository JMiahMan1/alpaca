#!/bin/bash
# Alpaca's studios (pictures, speech, music, podcasts, animations) from any job folder.
# Stays in the caller's folder; -P keeps Python from loading a job's own copy of
# the curator package instead of the installed one.
set -e
HERE="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"
[ -f "$HERE/curator/studio.py" ] || HERE=/app
export PYTHONPATH="$HERE"
exec python3 -P -m curator.studio "$@"
