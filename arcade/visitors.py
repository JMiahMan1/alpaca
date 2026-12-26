"""Who is asking: somebody at home, or a visitor from the internet.

The games are open to guests who were given a link or a code. What a visitor cannot do is look
around: the lists of running games hold codes and first names, so they answer only at home, and
somebody who tries codes until one fits is locked out.
"""
from __future__ import annotations

import ipaddress
import re
import threading
import time
from typing import Any

#: So many different codes that lead nowhere, within ``GUESS_SECONDS``, and a visitor must wait.
WRONG_CODES = 10
GUESS_SECONDS = 3600.0

#: Addresses no stranger on the internet can have: private networks, this machine, and the range
#: private networks such as Tailscale hand out. Python's ``is_private`` covers many more.
_HOUSE = [ipaddress.ip_network(n) for n in (
    "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "127.0.0.0/8", "169.254.0.0/16", "100.64.0.0/10", "::1/128", "fc00::/7", "fe80::/10")]

_CODE_PATHS = re.compile(r"^/api/(?:games/by-code|tv-home/tables|(?:party|jubilee|checkers)/rooms)/([^/]+)")

_wrong: dict[str, dict[str, float]] = {}
_lock = threading.Lock()


def _private(address: str) -> bool:
    try:
        ip = ipaddress.ip_address(address.strip())
    except ValueError:
        return False
    ip = getattr(ip, "ipv4_mapped", None) or ip
    return any(ip in net for net in _HOUSE if net.version == ip.version)


def address(request: Any) -> str:
    """The visitor's own address. Only a proxy inside the house is believed about it; it writes
    X-Real-IP itself, and adds the address it saw as the last one of X-Forwarded-For."""
    direct = request.remote_addr or ""
    if not _private(direct):
        return direct
    told = request.headers.get("X-Real-IP") or (request.headers.get("X-Forwarded-For") or "").split(",")[-1]
    return told.strip() or direct


def at_home(request: Any) -> bool:
    return _private(address(request))


def asked_code(request: Any) -> str:
    """The room code a request is about, from its address or from what it sends."""
    found = _CODE_PATHS.match(request.path)
    code = found.group(1) if found else ""
    if not code and request.method == "POST" and request.path.startswith("/api/") and request.path.endswith("/rooms"):
        body = request.get_json(silent=True)
        code = str(body.get("code") or "") if isinstance(body, dict) else ""
    return re.sub(r"[^A-Za-z0-9]", "", code).upper()[:8]


def locked_out(request: Any) -> bool:
    """True for a visitor who has tried too many codes that lead nowhere."""
    if at_home(request) or not asked_code(request):
        return False
    now = time.time()
    with _lock:
        tried = {c: t for c, t in _wrong.get(address(request), {}).items() if now - t < GUESS_SECONDS}
        return len(tried) >= WRONG_CODES


def note_answer(request: Any, status: int) -> None:
    """Remember a code that led nowhere. The same one again counts once: a phone keeps asking for a room that ended."""
    code = asked_code(request) if status == 404 else ""
    if not code or at_home(request):
        return
    now = time.time()
    with _lock:
        for who in [w for w, codes in _wrong.items() if all(now - t >= GUESS_SECONDS for t in codes.values())]:
            del _wrong[who]
        _wrong.setdefault(address(request), {}).setdefault(code, now)


def forget() -> None:
    with _lock:
        _wrong.clear()
