"""Harness registry: the single source of truth for all supported harnesses.

Entries: opencode, pi, claude_code, codex, cline, antigravity (CLI name 'agy').
Each provides display name, binary name/path and version check, sign-in status
(never exposing secrets), capability flags, and payment tier.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class HarnessInfo:
    id: str
    display_name: str
    cli_name: str
    can_run_job: bool
    can_continue_session: bool
    can_compact: bool
    can_read_history: bool
    can_take_message_while_running: bool
    can_choose_model: bool
    pricing: str  # "free", "subscription", "pay_per_use"

    def is_installed(self) -> bool:
        bin_name = os.environ.get(f"{self.id.upper()}_BIN", self.cli_name)
        return shutil.which(bin_name) is not None

    def get_version(self) -> str:
        bin_name = os.environ.get(f"{self.id.upper()}_BIN", self.cli_name)
        if not shutil.which(bin_name):
            return "not installed"
        try:
            res = subprocess.run([bin_name, "--version"], capture_output=True, text=True, errors="replace", timeout=3.0)
            if res.returncode == 0:
                out = (res.stdout or res.stderr).strip()
                return out.splitlines()[0] if out else "unknown"
        except Exception:
            pass
        return "installed"

    def is_signed_in(self) -> str:
        # Never read or show secrets. Return "yes", "no", or "unknown".
        # Only harnesses with a job client can verify sign-in status.
        # For others, return "unknown" since we cannot reliably determine it.
        # For opencode and pi, check for specific marker files that prove auth.
        if not self.can_run_job:
            return "unknown"
        # OpenCode stores an auth.json file when signed in
        if self.id == "opencode":
            auth_file = Path.home() / ".local" / "share" / "opencode" / "auth.json"
            if auth_file.exists():
                return "yes"
            return "unknown"
        # PI stores a credentials file when signed in
        if self.id == "pi":
            auth_file = Path.home() / ".pi" / "agent" / "auth.json"
            if auth_file.exists():
                return "yes"
            return "unknown"
        # Claude Code stores its OAuth credentials when signed in
        if self.id == "claude_code":
            auth_file = Path.home() / ".claude" / "credentials.json"
            if auth_file.exists():
                return "yes"
            return "no"
        # Codex stores its credentials when signed in
        if self.id == "codex":
            auth_file = Path.home() / ".codex" / "credentials.json"
            if auth_file.exists():
                return "yes"
            return "no"
        return "unknown"

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "display_name": self.display_name,
            "cli_name": self.cli_name,
            "installed": self.is_installed(),
            "version": self.get_version(),
            "signed_in": self.is_signed_in(),
            "can_run_job": self.can_run_job,
            "can_continue_session": self.can_continue_session,
            "can_compact": self.can_compact,
            "can_read_history": self.can_read_history,
            "can_take_message_while_running": self.can_take_message_while_running,
            "can_choose_model": self.can_choose_model,
            "pricing": self.pricing,
        }


HARNESS_REGISTRY: dict[str, HarnessInfo] = {
    "opencode": HarnessInfo(
        id="opencode",
        display_name="OpenCode",
        cli_name="opencode",
        can_run_job=True,
        can_continue_session=True,
        can_compact=True,
        can_read_history=True,
        can_take_message_while_running=True,
        can_choose_model=True,
        pricing="free",
    ),
    "pi": HarnessInfo(
        id="pi",
        display_name="Pi Coding Agent",
        cli_name="pi",
        can_run_job=True,
        can_continue_session=True,
        can_compact=True,
        can_read_history=True,
        can_take_message_while_running=True,
        can_choose_model=True,
        pricing="free",
    ),
    "claude_code": HarnessInfo(
        id="claude_code",
        display_name="Claude Code",
        cli_name="claude",
        can_run_job=True,
        can_continue_session=True,
        can_compact=False,
        can_read_history=True,
        can_take_message_while_running=False,
        can_choose_model=True,
        pricing="subscription",
    ),
    "codex": HarnessInfo(
        id="codex",
        display_name="Codex CLI",
        cli_name="codex",
        can_run_job=True,
        can_continue_session=True,
        can_compact=False,
        can_read_history=True,
        can_take_message_while_running=False,
        can_choose_model=True,
        pricing="subscription",
    ),
    "cline": HarnessInfo(
        id="cline",
        display_name="Cline",
        cli_name="cline",
        can_run_job=True,
        can_continue_session=True,
        can_compact=False,
        can_read_history=True,
        can_take_message_while_running=False,
        can_choose_model=True,
        pricing="free",
    ),
    "antigravity": HarnessInfo(
        id="antigravity",
        display_name="Antigravity",
        cli_name="agy",
        can_run_job=False,  # No job client yet
        can_continue_session=False,  # No job client yet
        can_compact=False,  # No job client yet
        can_read_history=True,
        can_take_message_while_running=False,  # No job client yet
        can_choose_model=True,
        pricing="free",
    ),
}

HARNESS_NAMES = tuple(HARNESS_REGISTRY.keys())

# Derived from the registry: harnesses that can be used for session reminders.
# A harness is eligible for reminders if it supports the can_take_message_while_running
# capability and its pricing is free or it is explicitly allowed.
REMINDER_HARNESSES: tuple[str, ...] = tuple(
    name for name, info in HARNESS_REGISTRY.items()
    if info.can_take_message_while_running and info.pricing == "free"
)

def subscription_harness_allowed(harness: str) -> bool:
    """A harness that uses a subscription or paid key is never chosen by Curator
    itself unless named in CURATOR_SUBSCRIPTION_HARNESSES. Free models first.
    """
    h = HARNESS_REGISTRY.get(harness)
    if h is None:
        return False
    if h.pricing == "free":
        return True
    allowed_raw = os.environ.get("CURATOR_SUBSCRIPTION_HARNESSES", "")
    allowed = {s.strip().lower() for s in allowed_raw.split(",") if s.strip()}
    return harness.lower() in allowed
