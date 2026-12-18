"""Idempotent PI credential sync, run once at container start.

``python -m curator.pi_setup`` populates PI's ``auth.json`` from the two
credential sources this host already maintains, without ever printing,
committing, or logging a secret value:

1. The OpenCode auth file mounted read-only at ``/opt/opencode-auth.json``
   (``CURATOR_OPENCODE_HOST_AUTH``), whose provider names are mapped to PI
   provider names (for example ``cloudflare-workers-ai`` -> ``cloudflare``,
   ``opencode`` -> ``opencode`` for the Zen key).
2. Provider environment keys from ``.env`` (``OPENROUTER_API_KEY``,
   ``NVIDIA_API_KEY``, ``OPENCODE_ZEN_API_KEY``, ``ORCAROUTER_API_KEY``,
   ``CLOUDFLARE_API_TOKEN``, ``HUGGING_FACE_TOKEN``, ``GROQ_API_KEY``,
   ``GEMINI_API_KEY``, ``COHERE_API_KEY``, ``OLLAMA_API_KEY``).

Merge rules, so a restart never destroys a working setup:

- An existing valid PI entry wins as it is (any non-``api_key`` credential
  type is left untouched; an entry only counts as valid with a non-empty
  key).
- A missing or blank entry is filled from the OpenCode auth file first, then
  from the environment. Nothing is ever written with a blank key.
- The file is written atomically (stage, chmod 0600, rename) and only
  ``auth.json`` is touched: PI's own ``settings.json`` and ``models-store.json``
  are never created or modified here, so the host's PI configuration stays
  exactly as the host left it.

A missing source is a warning, not a failure: with no OpenCode auth file the
environment keys still sync, and with neither the script exits zero so the
curator service still starts (PI jobs then fail with PI's own clear
credential error). Provider names and counts are printed; values never are.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .pi_client import default_agent_dir

#: Where the OpenCode auth file is mounted in the Curator image.
DEFAULT_HOST_AUTH = "/opt/opencode-auth.json"

#: OpenCode auth provider name -> PI provider name. Names PI does not know
#: are skipped rather than copied: an entry for an unknown provider is noise
#: in PI's auth file and never used.
OPENCODE_PROVIDER_MAP = {
    "openrouter": "openrouter",
    "nvidia": "nvidia",
    "nvidia-api": "nvidia",
    "opencode": "opencode",
    "cloudflare-workers-ai": "cloudflare",
    "cloudflare": "cloudflare",
    "huggingface": "huggingface",
    "groq": "groq",
    "google": "google",
    "gemini": "google",
    "cohere": "cohere",
    "ollama": "ollama",
    "orcarouter": "orcarouter",
    "deepseek": "deepseek",
    "anthropic": "anthropic",
    "openai": "openai",
}

#: Environment key -> PI provider name. PI also reads most of these natively;
#: writing them into auth.json makes the keys persist across container
#: rebuilds and visible to every PI invocation the same way.
PROVIDER_ENV_KEYS = {
    "OPENROUTER_API_KEY": "openrouter",
    "NVIDIA_API_KEY": "nvidia",
    "OPENCODE_ZEN_API_KEY": "opencode",
    "ORCAROUTER_API_KEY": "orcarouter",
    "CLOUDFLARE_API_TOKEN": "cloudflare",
    "HUGGING_FACE_TOKEN": "huggingface",
    "GROQ_API_KEY": "groq",
    "GEMINI_API_KEY": "google",
    "COHERE_API_KEY": "cohere",
    "OLLAMA_API_KEY": "ollama",
}


def _read_json(path: Path) -> Any:
    """Tolerant JSON read: missing or unreadable files are None."""
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, ValueError):
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def _is_valid_entry(entry: Any) -> bool:
    """True when an existing PI auth entry is one this script must not touch.

    Any credential shape that is not a plain API key (an OAuth token, say) is
    preserved as it is. An ``api_key`` entry counts as valid only with a
    non-empty key: a blank one is exactly what a restart must be allowed to
    fill, never to keep.
    """
    if not isinstance(entry, dict) or not entry:
        return False
    kind = str(entry.get("type") or "")
    if kind and kind != "api_key":
        return True
    return bool(str(entry.get("key") or "").strip())


def _entry_key(entry: Any) -> str:
    """The key of one OpenCode auth entry, whatever field it is stored in."""
    if not isinstance(entry, dict):
        return ""
    return str(entry.get("key") or entry.get("value") or "").strip()


def merged_pi_auth(
    host_auth: Mapping[str, Any] | None,
    pi_auth: Mapping[str, Any] | None,
    env: Mapping[str, str],
) -> dict[str, dict[str, Any]]:
    """The auth.json content after a sync: existing PI entries win, blanks fill."""
    merged: dict[str, dict[str, Any]] = {}
    for name, entry in (pi_auth or {}).items():
        if _is_valid_entry(entry):
            merged[str(name)] = dict(entry)
    for name, entry in (host_auth or {}).items():
        key = _entry_key(entry)
        if not key:
            continue
        pi_name = OPENCODE_PROVIDER_MAP.get(str(name).strip().lower())
        if not pi_name:
            continue
        current = merged.get(pi_name)
        if _is_valid_entry(current):
            continue
        filled: dict[str, Any] = dict(current) if isinstance(current, dict) else {}
        filled["type"] = "api_key"
        filled["key"] = key
        merged[pi_name] = filled
    for env_key, pi_name in PROVIDER_ENV_KEYS.items():
        if _is_valid_entry(merged.get(pi_name)):
            continue
        value = str(env.get(env_key, "") or "").strip()
        if not value:
            continue
        current = merged.get(pi_name)
        filled = dict(current) if isinstance(current, dict) else {}
        filled["type"] = "api_key"
        filled["key"] = value
        merged[pi_name] = filled
    # Cloudflare Workers AI needs the account id beside the token.
    account = str(env.get("CLOUDFLARE_ACCOUNT_ID", "") or "").strip()
    cloudflare = merged.get("cloudflare")
    if account and isinstance(cloudflare, dict):
        extra = dict(cloudflare.get("env") or {})
        extra.setdefault("CLOUDFLARE_ACCOUNT_ID", account)
        cloudflare["env"] = extra
    return merged


def _write_json_600(path: Path, payload: Any) -> None:
    """Atomic write with mode 0600: stage beside the target, chmod, rename."""
    staged = path.with_name(path.name + ".tmp")
    staged.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.chmod(staged, 0o600)
    os.replace(staged, path)


def prepare(pi_home: Path, *, host_auth_path: Path) -> tuple[Path, list[str]]:
    """Sync one PI agent directory; returns the auth path and provider names.

    Raises OSError when the directory cannot be written: the caller decides
    whether that is fatal (the service entry point treats it as a warning).
    """
    pi_home.mkdir(parents=True, exist_ok=True)
    auth_path = pi_home / "auth.json"
    host_auth = _read_json(host_auth_path)
    if host_auth is not None and not isinstance(host_auth, dict):
        host_auth = {}
    existing = _read_json(auth_path)
    if existing is not None and not isinstance(existing, dict):
        # A valid-JSON but non-object auth file is pathological: never
        # overwrite it, report it, and leave PI's own file alone.
        return auth_path, []
    merged = merged_pi_auth(host_auth or {}, existing or {}, os.environ)
    _write_json_600(auth_path, merged)
    return auth_path, sorted(merged)


def main() -> int:
    pi_home = default_agent_dir()
    host_auth_path = Path(os.environ.get("CURATOR_OPENCODE_HOST_AUTH", "").strip() or DEFAULT_HOST_AUTH)
    if not host_auth_path.is_file():
        print(f"pi_setup: no OpenCode auth file at {host_auth_path}; environment keys only", flush=True)
    try:
        auth_path, providers = prepare(pi_home, host_auth_path=host_auth_path)
    except OSError as exc:
        # Best effort by design: a PI credential problem must not take the
        # whole curator service down. PI jobs fail with PI's own error.
        print(f"pi_setup: cannot prepare {pi_home}: {exc}; PI jobs will fail until it is writable", flush=True)
        return 0
    if not providers:
        print(f"pi_setup: no provider credentials available for {pi_home}", flush=True)
        return 0
    # Names and counts only: a secret value is never printed, logged, or
    # committed. The auth file itself is mode 0600.
    print(f"pi_setup: {len(providers)} provider(s) in {auth_path}: {', '.join(providers)}", flush=True)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
