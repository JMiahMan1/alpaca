#!/bin/sh
# Make (or refresh) the Python venv SharedLLM curator jobs run their tests
# with: the test tools and every service's requirements, as SharedLLM's CI
# installs them (.github/actions/soa-python-deps). It lives on the data volume
# so an image rebuild keeps it. Run inside the curator container:
#   docker exec -i alpaca-curator sh -s < scripts/curator-sharedllm-venv.sh
# Workers use it as /app/data/curator/venvs/sharedllm/bin/pytest.
set -eu
REPO=${1:-/app/data/curator/worktrees/SharedLLM}
VENV=/app/data/curator/venvs/sharedllm
python3 -m venv "$VENV"
PIP="$VENV/bin/pip"
"$PIP" install -q --upgrade pip
"$PIP" install -q torch --index-url https://download.pytorch.org/whl/cpu
"$PIP" install -q pytest pytest-cov pytest-mock pytest-asyncio pytest-split pytest-timeout \
    "fakeredis[lua]" respx anyio httpx fastapi uvicorn sqlmodel cryptography pydantic requests ruff mypy \
    pytest-httpx icalendar
for req in "$REPO"/services/*/requirements.txt; do
    "$PIP" install -q -r "$req"
done
[ -f "$REPO/requirements-test.txt" ] && "$PIP" install -q -r "$REPO/requirements-test.txt"
"$VENV/bin/python" --version
"$VENV/bin/pytest" --version
