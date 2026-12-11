"""Prepare the curator container's OpenCode home before the service starts.

``python -m curator.opencode_setup`` runs from Dockerfile.curator's start
command. The host lends its OpenCode config and auth read-only, under
/opt/opencode-config and /opt/opencode-auth.json; OpenCode 2.x writes to both
places, so this copies them into the runtime user's writable home.

The Zen key in the host's auth.json can lag behind the one Alpaca is set up
with: when OPENCODE_ZEN_API_KEY is set, it becomes the "opencode" provider's
key, so the curator uses the same Zen key as the rest of Alpaca. OpenCode 2.x
imports auth.json into its own credential store only once, so the key is also
connected through OpenCode's API whenever the active Zen credential differs.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

HOST_CONFIG = Path(os.environ.get("CURATOR_OPENCODE_HOST_CONFIG", "/opt/opencode-config"))
HOST_AUTH = Path(os.environ.get("CURATOR_OPENCODE_HOST_AUTH", "/opt/opencode-auth.json"))


def merged_auth(host_auth: dict[str, Any], zen_key: str) -> dict[str, Any]:
    """The host's auth entries, with the Zen key in place when one is given."""
    auth = {name: dict(entry) for name, entry in host_auth.items() if isinstance(entry, dict)}
    if zen_key:
        auth["opencode"] = {**auth.get("opencode", {}), "type": "api", "key": zen_key}
    return auth


def prepare(home: Path, *, host_config: Path = HOST_CONFIG, host_auth: Path = HOST_AUTH, zen_key: str = "") -> Path:
    """Copy config, write auth.json (mode 600), and return the auth path."""
    config_dir = home / ".config" / "opencode"
    data_dir = home / ".local" / "share" / "opencode"
    config_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    if host_config.is_dir():
        shutil.copytree(host_config, config_dir, dirs_exist_ok=True)
    try:
        loaded = json.loads(host_auth.read_text())
    except (OSError, ValueError):
        loaded = {}
    auth = merged_auth(loaded if isinstance(loaded, dict) else {}, zen_key.strip())
    target = data_dir / "auth.json"
    # Write beside it and rename over it: the rename succeeds even when an old
    # auth.json belongs to another user (an earlier file bind mount left a
    # root-owned one in the volume), and a reader never sees half a file.
    staging = data_dir / ".auth.json.tmp"
    staging.unlink(missing_ok=True)
    fd = os.open(staging, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as handle:
        json.dump(auth, handle, indent=2)
    os.replace(staging, target)
    return target


#: Runs an opencode CLI argv from a directory and returns (exit code, stdout).
OpenCodeRun = Callable[[list[str], str], tuple[int, str]]


def _run_opencode(argv: list[str], cwd: str) -> tuple[int, str]:
    result = subprocess.run(["opencode", *argv], cwd=cwd, capture_output=True, text=True, timeout=120)
    return result.returncode, result.stdout


def active_zen_key(credentials: object) -> str | None:
    """The key of the active "opencode" credential in an /api/credential answer."""
    rows = credentials.get("data") if isinstance(credentials, dict) else credentials
    for row in rows if isinstance(rows, list) else []:
        if isinstance(row, dict) and row.get("integrationID") == "opencode" and row.get("active"):
            value = row.get("value")
            return str(value.get("key") or "") if isinstance(value, dict) else ""
    return None


def connect_zen_key(
    zen_key: str,
    *,
    cwd: str,
    run: OpenCodeRun = _run_opencode,
    attempts: int = 4,
    delay: float = 5.0,
    sleep: Callable[[float], None] = time.sleep,
) -> str:
    """Make zen_key OpenCode's active Zen credential; say what was done.

    The first opencode call starts OpenCode's background service, and calls
    made while it starts can fail, so a failed attempt is retried after
    ``delay`` seconds, up to ``attempts`` times.
    """
    if not zen_key:
        return "no OPENCODE_ZEN_API_KEY"
    outcome = "zen key connect not tried"
    for attempt in range(max(1, attempts)):
        if attempt:
            sleep(delay)
        code, out = run(["api", "GET", "/api/credential"], cwd)
        if code != 0:
            outcome = f"credential list failed (exit {code})"
            continue
        try:
            current = active_zen_key(json.loads(out))
        except ValueError:
            outcome = "credential list was not JSON"
            continue
        if current == zen_key:
            return "zen key already active"
        body = json.dumps({"key": zen_key, "label": "Alpaca OPENCODE_ZEN_API_KEY"})
        code, _ = run(["api", "POST", "/api/integration/opencode/connect/key", "--data", body], cwd)
        if code == 0:
            return "zen key connected"
        outcome = f"zen key connect failed (exit {code})"
    return outcome


def main() -> None:
    zen_key = os.environ.get("OPENCODE_ZEN_API_KEY", "").strip()
    target = prepare(Path.home(), zen_key=zen_key)
    providers = sorted(json.loads(target.read_text()))
    print(f"opencode auth ready: {', '.join(providers) or 'no providers'}", flush=True)
    try:
        print(f"opencode: {connect_zen_key(zen_key, cwd=str(Path.home()))}", flush=True)
    except (OSError, subprocess.SubprocessError) as exc:
        # The service still starts: discovery reports what OpenCode can reach.
        print(f"opencode: zen key connect skipped ({type(exc).__name__})", flush=True)


if __name__ == "__main__":
    main()
