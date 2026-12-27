"""Pi for every model that works with it, OpenCode for the rest (the user's decision of Dec 26, 2026).

Pi is a program of its own for each job: it needs less memory, and when it ends it takes no other job along.
Not every service lets it in. Which ones do not is learned from their own answer, and forgotten after a week.
"""
from __future__ import annotations

import json
import re
import threading
import time
from collections.abc import Callable
from typing import Any

#: The model answered, but not to Pi: it belongs to OpenCode, Pi has no such service, or the address differs there.
REFUSES_PI = re.compile(
    r"free models work in opencode|no api key (?:found )?for|unknown provider \"|no models? (?:found|match)|\b404\b[^\n]{0,40}(?:page not found|no body)",
    re.IGNORECASE,
)
ASK_AGAIN_S = 7 * 86400.0
SWITCH = "pi_first"  # "0" in the maintenance values: everything runs in OpenCode again
REFUSED = "pi_refused"


class PiFirst:
    """Both harnesses as one client: a run goes by its model, everything about a session by who holds it."""

    def __init__(self, opencode: Any, pi: Any, store: Any, clock: Callable[[], float] = time.time) -> None:
        self.opencode, self.pi, self.store, self.clock = opencode, pi, store, clock
        self._lock = threading.Lock()

    def _refused(self) -> dict[str, Any]:
        try:
            known = json.loads(self.store.maintenance_get(REFUSED) or "{}")
        except ValueError:
            known = {}
        return known if isinstance(known, dict) else {}

    def takes_pi(self, model: str) -> bool:
        said = self._refused().get(model)
        return not said or self.clock() - float(said.get("at") or 0) > ASK_AGAIN_S

    def refuse(self, model: str, why: str) -> None:
        """Remember that this model does not work with Pi."""
        with self._lock:
            known = self._refused()
            known[model] = {"at": self.clock(), "why": why[:200]}
            self.store.maintenance_set(REFUSED, json.dumps(known))

    def for_model(self, model: str) -> str:
        """``pi`` or ``opencode``: what runs this model now."""
        return "pi" if self.store.maintenance_get(SWITCH) != "0" and self.takes_pi(model) else "opencode"

    @staticmethod
    def holder(session_id: str) -> str:
        return "opencode" if session_id.startswith("ses_") else "pi"

    def run(self, model: str, prompt: str, *, cwd: str, log_path: str | None = None, session_id: str | None = None) -> Any:
        name = self.holder(session_id) if session_id else self.for_model(model)
        return getattr(self, name).run(model, prompt, cwd=cwd, log_path=log_path, session_id=session_id)

    def list_sessions(self, *, cwd: str) -> list[dict[str, Any]]:
        return [*self.opencode.list_sessions(cwd=cwd), *self.pi.list_sessions(cwd=cwd)]

    def __getattr__(self, name: str) -> Any:
        own = getattr(self.opencode, name)
        if not callable(own):
            return own

        def by_session(*args: Any, **kwargs: Any) -> Any:
            session = str(kwargs.get("session_id") or (args[0] if args else "") or "")
            # Only an id of Pi's own form: a model, a path or a text goes to OpenCode as before.
            if re.fullmatch(r"[0-9a-f]{8}-[0-9a-f-]{27}", session) and hasattr(self.pi, name):
                return getattr(self.pi, name)(*args, **kwargs)
            return own(*args, **kwargs)

        return by_session
