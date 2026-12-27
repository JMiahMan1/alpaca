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

Additionally, this module configures OpenCode's folder permissions and shell
to enforce job write confinement (brief points 2 and 3):
  - external_directory: deny rules prevent writing to other worktrees
  - SHELL variable set so the shared service uses confine as its shell
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import shutil
import subprocess
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

HOST_CONFIG = Path(os.environ.get("CURATOR_OPENCODE_HOST_CONFIG", "/opt/opencode-config"))
HOST_AUTH = Path(os.environ.get("CURATOR_OPENCODE_HOST_AUTH", "/opt/opencode-auth.json"))
HOST_SSH = Path(os.environ.get("CURATOR_OPENCODE_HOST_SSH", "/opt/ssh"))

_SSH_PUBLIC_NAMES = frozenset({"known_hosts", "known_hosts.old", "config", "authorized_keys"})
_SSH_DEFAULT_CONFIG = """\
Host 192.168.2.43 192.168.2.205 host.docker.internal
    User jeremiah
    StrictHostKeyChecking accept-new
    BatchMode yes

Host *
    StrictHostKeyChecking accept-new
    BatchMode yes
"""

# OpenCode namespaces local models as 'alpaca-local/<model>'.
LOCAL_OPENCODE_PROVIDER = "alpaca-local"


def merged_auth(host_auth: dict[str, Any], zen_key: str) -> dict[str, Any]:
    """The host's auth entries, with the Zen key in place when one is given."""
    auth = {name: dict(entry) for name, entry in host_auth.items() if isinstance(entry, dict)}
    if zen_key:
        auth["opencode"] = {**auth.get("opencode", {}), "type": "api", "key": zen_key}
    return auth


def confine_shell_path(home: Path | None = None) -> Path:
    """Where the shell of the agents' commands is installed: CURATOR_CONFINE_SHELL, or below ``home``."""
    configured = os.environ.get("CURATOR_CONFINE_SHELL", "").strip()
    return Path(configured) if configured else (home or Path.home()) / ".local" / "bin" / "curator-confine"


def install_confine_shell(wrapper_path: str | Path | None = None) -> Path:
    """Install a small wrapper script that runs curator.confine as a shell.

    OpenCode runs commands as ``$SHELL -c <command>``.  The wrapper makes the
    confine module act as that shell: it confines itself (Landlock) and then
    execs the real bash with the arguments unchanged.
    """
    target = Path(wrapper_path) if wrapper_path else confine_shell_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    # By its path, and nothing added to the environment: PYTHONPATH would make every Alpaca
    # job test the running Curator's code instead of its own.
    program = Path(__file__).resolve().with_name("confine.py")
    python = os.environ.get("CURATOR_PYTHON", "") or shutil.which("python3") or "/usr/bin/python3"
    script = f"""#!/bin/sh
exec nice -n 15 {python} -I "{program}" "$@"
"""
    staging = target.with_name("." + target.name + ".tmp")
    staging.write_text(script)
    staging.chmod(0o755)
    os.replace(staging, target)
    return target


def use_confine_shell() -> bool:
    """Every OpenCode service started from here on runs its commands as ``$SHELL -c <command>``: confined."""
    shell = confine_shell_path()
    if not os.access(shell, os.X_OK):
        return False
    os.environ["SHELL"] = str(shell)
    return True


def keep_confine_shell() -> None:
    """Put the shell of the jobs back when something else took its place."""
    target = confine_shell_path()
    if not os.environ.get("CURATOR_CONFINE_SHELL", "").strip() or not target.parent.is_dir():
        return
    program = str(Path(__file__).resolve().with_name("confine.py"))
    try:
        if f'"{program}"' in target.read_text():
            return
    except OSError:
        pass
    logging.getLogger("curator.opencode_setup").error("the shell that confines the jobs was replaced or missing; it is put back")
    install_confine_shell(target)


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
    # Configure OpenCode folder permissions (brief point 3): deny writes to
    # paths outside the project so the shared service cannot edit other
    # worktrees through its edit/write tools.
    _configure_opencode_permissions(config_dir)
    # The shell of the agents' commands (``curator serve`` points SHELL at it).
    install_confine_shell(confine_shell_path(home))
    return target


def _configure_opencode_permissions(config_dir: Path) -> None:
    """Configure OpenCode external_directory permissions (brief point 3).

    Edits the copied config (never the read-only host mount) so that writes
    outside the project are denied by default.  This blocks the shared
    service's edit/write tools from modifying other worktrees while keeping
    /tmp available.  The rule is nested under the real
    permission.external_directory key.
    """
    config = _load_opencode_config(config_dir)
    if not config and any((config_dir / name).exists() for name in ("opencode.jsonc", "opencode.json")):
        # Written back it would hold nothing but this rule, without a single provider.
        print("curator: the OpenCode settings could not be read; the folder rule was not added")
        return

    permission = config.get("permission")
    if not isinstance(permission, dict):
        permission = {}

    ext = permission.get("external_directory")
    if not isinstance(ext, dict):
        ext = {}

    # The last rule that fits wins, so "*" comes first: at the end it also refused /tmp,
    # the job's brief and OpenCode's own saved tool output, and jobs lost their task.
    briefs = Path(__file__).resolve().parents[1] / os.environ.get("CURATOR_BRIEF_DIR", "data/curator/briefs")
    readable = ("/tmp", str(briefs), str(config_dir.parents[1] / ".local/share/opencode/tool-output"))
    ext = {"*": "deny", **{k: v for k, v in ext.items() if k != "*"}}
    for folder in readable:
        ext[folder] = ext[f"{folder}/**"] = "allow"
    permission["external_directory"] = ext
    config["permission"] = permission

    # Write back as JSON (valid JSONC).  Prefer the existing file name.
    jsonc = config_dir / "opencode.jsonc"
    json_file = config_dir / "opencode.json"
    target = jsonc if jsonc.exists() else (json_file if json_file.exists() else jsonc)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        staging = target.with_name("." + target.name + ".tmp")
        staging.write_text(json.dumps(config, indent=2) + "\n")
        os.replace(staging, target)
    except OSError:
        return


def prepare_ssh(home: Path, *, host_ssh: Path = HOST_SSH) -> Path | None:
    """Copy host SSH keys into ``home/.ssh`` with strict OpenSSH permissions.

    Only regular files are copied (skipping agent sockets/subdirectories).
    Private keys get mode ``0600`` and ``~/.ssh`` gets ``0700``. When no host
    SSH ``config`` exists, a non-interactive default config is written so
    headless workers never hang on host-key prompts.
    """
    if not host_ssh.is_dir():
        return None
    ssh_dir = home / ".ssh"
    ssh_dir.mkdir(parents=True, exist_ok=True)
    ssh_dir.chmod(0o700)
    copied = 0
    for entry in sorted(host_ssh.iterdir()):
        try:
            if not entry.is_file() or entry.is_symlink():
                continue
        except OSError:
            continue
        dest = ssh_dir / entry.name
        is_public = entry.name.endswith(".pub") or entry.name in _SSH_PUBLIC_NAMES
        mode = 0o644 if is_public else 0o600
        staging = ssh_dir / f".{entry.name}.tmp"
        staging.unlink(missing_ok=True)
        try:
            data = entry.read_bytes()
            fd = os.open(staging, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
            os.replace(staging, dest)
            dest.chmod(mode)
            copied += 1
        except OSError:
            staging.unlink(missing_ok=True)
            continue
    config_file = ssh_dir / "config"
    if not config_file.exists():
        config_file.write_text(_SSH_DEFAULT_CONFIG)
        config_file.chmod(0o600)
    return ssh_dir if copied or config_file.exists() else None


def _strip_jsonc(text: str) -> str:
    """Strip ``//`` and ``/* */`` comments (outside strings) and trailing commas from JSONC.

    Valid JSON is valid JSONC, so the cleaned text parses with ``json.loads``.
    """
    out: list[str] = []
    i = 0
    n = len(text)
    in_string = False
    while i < n:
        c = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if in_string:
            out.append(c)
            if c == "\\" and nxt:
                out.append(nxt)
                i += 2
                continue
            if c == '"':
                in_string = False
            i += 1
            continue
        if c == "/" and nxt == "/":
            i += 2
            while i < n and text[i] != "\n":
                i += 1
            continue
        if c == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (text[i] == "*" and text[i + 1] == "/"):
                i += 1
            i += 2
            continue
        if c == '"':
            in_string = True
            out.append(c)
            i += 1
            continue
        out.append(c)
        i += 1
    cleaned = "".join(out)
    # Drop trailing commas before a closing brace or bracket.
    return re.sub(r",(\s*[}\]])", r"\1", cleaned)


def _load_opencode_config(config_dir: Path) -> dict[str, Any]:
    """Read opencode.jsonc (preferred) or opencode.json, parsing JSONC cleanly.

    Returns an empty dict when neither file exists or the content is not JSON.
    """
    jsonc = config_dir / "opencode.jsonc"
    json_file = config_dir / "opencode.json"
    try:
        target = jsonc if jsonc.exists() else json_file
        if not target.exists():
            return {}
        return json.loads(_strip_jsonc(target.read_text()))
    except (OSError, ValueError):
        return {}


def _provider_base_url(provider: Any) -> str | None:
    options = provider.get("options") if isinstance(provider, dict) else None
    if isinstance(options, dict):
        url = options.get("baseURL")
        return str(url) if url is not None else None
    return None


def _is_localhost_11434(url: str) -> bool:
    return url in ("http://localhost:11434/v1", "http://127.0.0.1:11434/v1")


def _is_remote_host(url: str) -> bool:
    """True when the URL names a non-localhost host (host.docker.internal counts)."""
    return (urlparse(url).hostname or "").lower() not in ("localhost", "127.0.0.1")


def _route_native_id(route: Any) -> str:
    if isinstance(route, str):
        return route
    if isinstance(route, dict):
        return str(route.get("native_id") or route.get("id") or "").strip()
    return str(getattr(route, "native_id", "") or "").strip()


def _route_context(route: Any) -> int:
    if isinstance(route, dict):
        return int(route.get("context_tokens") or 0) or 0
    return int(getattr(route, "context_tokens", None) or 0) or 0


def sync_local_provider(
    config_dir: Path | str,
    *,
    proxy_url: str,
    models: Sequence[Any] = (),
) -> None:
    """Register the Alpaca Local OpenCode provider and repair stale localhost URLs.

    Reads opencode.jsonc/opencode.json from ``config_dir`` (preserving every other
    provider and secret), writes back valid JSON (valid JSONC too), and never
    raises: a read-only directory or bad config is silently skipped.

    When ``proxy_url`` names a non-localhost host (for example
    ``http://host.docker.internal:11434`` inside the curator container), any
    stale ``http://localhost:11434/v1`` or ``http://127.0.0.1:11434/v1`` baseURL
    on an existing local-server/ollama provider is rewritten to the live proxy.
    """
    config_dir = Path(config_dir)
    try:
        config_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        return
    config = _load_opencode_config(config_dir)
    if not isinstance(config, dict):
        config = {}
    providers = config.get("provider")
    if not isinstance(providers, dict):
        providers = {}
        config["provider"] = providers

    # OpenCode 2.5.1's config key is 'provider' (singular). A previous version
    # wrote a stray 'providers' dict holding only 'alpaca-local'; drop it so it
    # can never shadow the live singular key.
    stray = config.get("providers")
    if isinstance(stray, dict) and set(stray) == {"alpaca-local"}:
        del config["providers"]

    base_url = f"{str(proxy_url).rstrip('/')}/v1"
    remote = _is_remote_host(str(proxy_url))

    # Repair stale localhost baseURLs on the container's copied local providers.
    if remote:
        for key, provider in providers.items():
            if not isinstance(provider, dict):
                continue
            name = str(provider.get("name") or "").lower()
            is_local_server = any(
                token in key or token in name
                for token in ("local-server", "ollama")
            )
            if is_local_server and _is_localhost_11434(str(_provider_base_url(provider) or "")):
                options = provider.setdefault("options", {})
                options["baseURL"] = base_url

    # Build the Alpaca Local provider from the discovered local models.
    # OpenCode namespaces models as '<provider_key>/<model_key>', so strip a
    # leading 'alpaca-local/' prefix from each model ID before using it as the
    # key inside provider['alpaca-local']['models'].
    model_entries: dict[str, Any] = {}
    for route in models:
        model_id = _route_native_id(route)
        if not model_id:
            continue
        if model_id.startswith(LOCAL_OPENCODE_PROVIDER + "/"):
            model_id = model_id[len(LOCAL_OPENCODE_PROVIDER) + 1:]
        if not model_id:
            continue
        ctx = _route_context(route) or 8192
        model_entries[model_id] = {
            "name": model_id,
            "limit": {"context": ctx, "output": min(ctx // 2, 16384)},
        }

    providers["alpaca-local"] = {
        "npm": "@ai-sdk/openai-compatible",
        "name": "Alpaca Local",
        "options": {
            "baseURL": base_url,
            # Every Curator request enters alpaca-proxy at PRIORITY_LOW: immediately
            # pre-emptible by household voice (PRIORITY_HIGH) and always behind
            # interactive chat (PRIORITY_NORMAL).
            "headers": {"X-Priority": "low", "X-Alpaca-Priority": "low", "X-Source": "curator"},
        },
        "models": model_entries,
    }

    # Write back valid JSON to the file that existed, otherwise opencode.jsonc.
    jsonc = config_dir / "opencode.jsonc"
    json_file = config_dir / "opencode.json"
    try:
        target = jsonc if jsonc.exists() else (json_file if json_file.exists() else jsonc)
        tmp = target.with_name(target.name + ".tmp")
        tmp.write_text(json.dumps(config, indent=2) + "\n")
        os.replace(tmp, target)
    except OSError:
        pass


def sync_local_opencode_models(models: Sequence[Any] = (), *, proxy_url: str | None = None) -> None:
    """Convenience hook: sync the alpaca-local provider into the writable OpenCode config dir.

    Called on startup and after a local_proxy catalog refresh. Best-effort.
    """
    proxy_url = proxy_url or os.environ.get("PROXY_URL", "http://127.0.0.1:11434")
    config_dir = Path(
        os.environ.get("CURATOR_OPENCODE_CONFIG_DIR", str(Path.home() / ".config" / "opencode"))
    )
    with contextlib.suppress(Exception):
        sync_local_provider(config_dir, proxy_url=proxy_url, models=models)


def local_models(proxy_url: str, *, tries: int = 10) -> list[Any]:
    """The models Alpaca offers now; waits a little, since both may be starting together."""
    from .catalog import discover_local

    for attempt in range(tries):
        with contextlib.suppress(Exception):
            routes, _report = discover_local(proxy_base_url=proxy_url)
            if routes:
                return list(routes)
        if attempt + 1 < tries:
            time.sleep(3.0)
    return []


#: Runs an opencode CLI argv from a directory and returns (exit code, stdout).
OpenCodeRun = Callable[[list[str], str], tuple[int, str]]


def _run_opencode(argv: list[str], cwd: str) -> tuple[int, str]:
    result = subprocess.run(["opencode", *argv], cwd=cwd, capture_output=True, text=True, errors="replace", timeout=120)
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
    # Before the first opencode call: that one starts the service all jobs share. Without this it ran every
    # command of every job unconfined, and a job installed packages into Curator's own Python (Dec 26, 2026).
    if not use_confine_shell():
        print("opencode: the shell that confines the jobs is missing", flush=True)
    providers = sorted(json.loads(target.read_text()))
    print(f"opencode auth ready: {', '.join(providers) or 'no providers'}", flush=True)
    try:
        ssh_dir = prepare_ssh(Path.home())
        if ssh_dir is not None:
            print(f"opencode ssh ready: {ssh_dir}", flush=True)
    except OSError as exc:
        print(f"opencode ssh skipped ({type(exc).__name__})", flush=True)
    # Self-heal: register the Alpaca Local OpenCode provider (and repair any
    # stale localhost proxy URL copied from the host config) before OpenCode
    # starts. Best-effort: never keeps the service from coming up.
    # OpenCode reads its config once, at its start. An empty list here meant
    # "Model unavailable" for every local model until OpenCode started again.
    proxy_url = os.environ.get("PROXY_URL", "http://127.0.0.1:11434")
    try:
        models = local_models(proxy_url)
        print(f"opencode: {len(models)} local model(s) registered", flush=True)
        sync_local_opencode_models(models, proxy_url=proxy_url)
    except Exception:
        print("opencode: local provider sync skipped", flush=True)
    try:
        print(f"opencode: {connect_zen_key(zen_key, cwd=str(Path.home()))}", flush=True)
    except (OSError, subprocess.SubprocessError) as exc:
        # The service still starts: discovery reports what OpenCode can reach.
        print(f"opencode: zen key connect skipped ({type(exc).__name__})", flush=True)


if __name__ == "__main__":
    main()
