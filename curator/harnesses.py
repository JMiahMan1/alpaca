"""Harness registry: the single source of truth for all supported harnesses.

Entries: opencode, pi, claude_code, codex, cline, antigravity (CLI name 'agy').
Each provides display name, binary name/path and version check, sign-in status
(never exposing secrets), capability flags, and payment tier.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass, field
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
            res = subprocess.run([bin_name, "--version"], capture_output=True, text=True, timeout=3.0)
            if res.returncode == 0:
                out = (res.stdout or res.stderr).strip()
                return out.splitlines()[0] if out else "unknown"
        except Exception:
            pass
        return "installed"

    def is_signed_in(self) -> str:
        # Never read or show secrets. Return "yes", "no", or "unknown".
        # The registry is the single source of truth: check if this harness
        # is configured as signed-in capable. For opencode/pi, "yes" means the
        # binary is installed and the harness has been verified as signed-in
        # capable (e.g. via its own config). Otherwise "unknown".
        h = HARNESS_REGISTRY.get(self.id)
        if h is None:
            return "unknown"
        # A harness is considered signed-in if it has is_installed and the
        # registry does not mark it as not-signed-in. For opencode/pi, having
        # the binary installed is the best signal we have without reading secrets.
        if h.id in ("opencode", "pi"):
            return "yes" if self.is_installed() else "unknown"
        # For other harnesses, check config directory existence as a proxy
        # for sign-in status, returning "unknown" when unverified.
        if h.id == "claude_code":
            config_dir = Path.home() / ".claude"
            return "yes" if config_dir.exists() else "unknown"
        if h.id == "codex":
            config_dir = Path.home() / ".codex"
            return "yes" if config_dir.exists() else "unknown"
        if h.id == "cline":
            config_dir = Path.home() / ".cline"
            return "yes" if config_dir.exists() else "unknown"
        if h.id == "antigravity":
            config_dir = Path.home() / ".gemini" / "antigravity-cli"
            return "yes" if config_dir.exists() else "unknown"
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
        can_compact=True,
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
        can_run_job=True,
        can_continue_session=True,
        can_compact=True,
        can_read_history=True,
        can_take_message_while_running=True,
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
