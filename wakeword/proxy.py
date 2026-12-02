"""Pause and resume the household home model around a training run.

Training needs the GPU to itself, so the proxy must not reload the chat model
under it. Pausing must be reversible: the previous ``PROXY_HOME_MODEL`` line is
saved verbatim to a dedicated state file and restored exactly on resume. No
model name is assumed, and pausing twice refuses instead of overwriting the
saved line.

The proxy still has to be restarted for the change to take effect; callers
print that step for the user:

    sudo docker compose up -d alpaca-proxy
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

HOME_MODEL_KEY = "PROXY_HOME_MODEL"
STATE_SUFFIX = ".wakeword-paused"
COMPOSE_STEP = "sudo docker compose up -d alpaca-proxy"


class ProxyStateError(RuntimeError):
    pass


def _env_path(value: str | Path | None) -> Path:
    return Path(value).expanduser() if value else Path(".env")


def _state_path(env_path: Path, value: str | Path | None = None) -> Path:
    if value:
        return Path(value).expanduser()
    return env_path.parent / (env_path.name + STATE_SUFFIX)


def _read(path: Path) -> str:
    if not path.is_file():
        raise ProxyStateError(f"no such file: {path}")
    return path.read_bytes().decode("utf-8")


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))


def _is_home_model_line(line: str) -> bool:
    return line.startswith(HOME_MODEL_KEY + "=")


def _line_at(lines: list[str], index: int) -> str:
    """The line with the newline it had in the file (split on ``\\n``)."""
    return lines[index] + ("\n" if index < len(lines) - 1 else "")


def pause_home_model(
    env_path: str | Path | None = None,
    state_path: str | Path | None = None,
) -> dict[str, Any]:
    """Save the current home-model line, then blank it. Refuses a second pause."""
    env = _env_path(env_path)
    state = _state_path(env, state_path)
    if state.exists():
        raise ProxyStateError(
            f"the home model is already paused (state file {state}); resume it before pausing again"
        )
    text = _read(env)
    lines = text.split("\n")
    matches = [index for index, line in enumerate(lines) if _is_home_model_line(line)]
    if matches:
        saved = _line_at(lines, matches[0])
        for index in matches:
            ending = "\r" if lines[index].endswith("\r") else ""
            lines[index] = f"{HOME_MODEL_KEY}={ending}"
    else:
        saved = ""
        if lines and lines[-1] == "":
            lines.insert(len(lines) - 1, f"{HOME_MODEL_KEY}=")
        else:
            lines.append(f"{HOME_MODEL_KEY}=")
    _write(state, saved)
    _write(env, "\n".join(lines))
    return {
        "paused": True,
        "env": str(env),
        "state": str(state),
        "saved": saved,
        "compose": COMPOSE_STEP,
    }


def resume_home_model(
    env_path: str | Path | None = None,
    state_path: str | Path | None = None,
) -> dict[str, Any]:
    """Restore the saved line exactly, then delete the state file."""
    env = _env_path(env_path)
    state = _state_path(env, state_path)
    if not state.exists():
        return {
            "resumed": False,
            "env": str(env),
            "state": str(state),
            "message": f"no pause state at {state}; nothing to restore",
            "compose": COMPOSE_STEP,
        }
    saved = _read(state)
    text = _read(env)
    lines = text.split("\n")
    matches = [index for index, line in enumerate(lines) if _is_home_model_line(line)]
    if saved:
        saved_line = saved[:-1] if saved.endswith("\n") else saved
        if matches:
            lines[matches[0]] = saved_line
            for index in reversed(matches[1:]):
                del lines[index]
        elif text == "":
            # The key was not in the file and the file is empty: restore exactly.
            lines = [saved_line]
        elif lines and lines[-1] == "":
            lines.insert(len(lines) - 1, saved_line)
        else:
            lines.append(saved_line)
    else:
        for index in reversed(matches):
            del lines[index]
    _write(env, "\n".join(lines))
    state.unlink()
    return {
        "resumed": True,
        "env": str(env),
        "state": str(state),
        "restored": saved,
        "compose": COMPOSE_STEP,
    }


def home_model_status(
    env_path: str | Path | None = None,
    state_path: str | Path | None = None,
) -> dict[str, Any]:
    """Report whether the pause is in effect and what is currently in ``.env``."""
    env = _env_path(env_path)
    state = _state_path(env, state_path)
    text = _read(env)
    current: str | None = None
    for line in text.split("\n"):
        if _is_home_model_line(line):
            current = line.split("=", 1)[1].rstrip("\r")
            break
    saved: str | None = _read(state) if state.is_file() else None
    return {
        "paused": state.is_file(),
        "env": str(env),
        "state": str(state),
        "current": current,
        "saved": saved,
    }
