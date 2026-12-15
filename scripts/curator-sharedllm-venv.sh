#!/bin/sh
# Make (or refresh) the Python venv SharedLLM curator jobs run their tests
# with: Python 3.11, the test tools and the service requirements SharedLLM CI
# installs (.github/actions/soa-python-deps). uv fetches Python 3.11; it and
# the venv live on the data volume so an image rebuild keeps them. Run:
#   docker exec -i alpaca-curator sh -s < scripts/curator-sharedllm-venv.sh
# Workers use it as /app/data/curator/venvs/sharedllm/bin/pytest.
set -eu
REPO=${1:-/app/data/curator/worktrees/SharedLLM}
BASE=/app/data/curator/venvs
VENV=$BASE/sharedllm
export UV_PYTHON_INSTALL_DIR=$BASE/python UV_CACHE_DIR=$BASE/uv-cache
python3 -m venv "$BASE/uv-tool"
"$BASE/uv-tool/bin/pip" install -q uv
UV="$BASE/uv-tool/bin/uv"
rm -rf "$VENV"
"$UV" venv -q --python 3.11 "$VENV"
pipi() { VIRTUAL_ENV="$VENV" "$UV" pip install -q "$@"; }
pipi torch --index-url https://download.pytorch.org/whl/cpu
pipi pytest pytest-cov pytest-mock pytest-asyncio pytest-split pytest-timeout \
    "fakeredis[lua]" respx anyio httpx fastapi uvicorn sqlmodel cryptography pydantic requests ruff mypy \
    pytest-httpx icalendar
# The services SharedLLM CI installs, in its order (soa-python-deps), then the
# small ones it leaves out whose pins do not clash. Not control_plane or
# workspace_runtime (old pydantic pins that break telemetry), not rag (models).
for svc in identity execution gateway storage bible health automation telemetry homehub geo garden logging; do
    pipi -r "$REPO/services/$svc/requirements.txt"
done
"$VENV/bin/python" -c "import torch, sys; v = torch.__version__; sys.exit(0 if '+cpu' in v else 'torch is not the CPU build: ' + v)"
rm -rf "$UV_CACHE_DIR"
"$VENV/bin/python" --version
"$VENV/bin/pytest" --version
