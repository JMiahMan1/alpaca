"""The native agent-harness transport (OpenCode in phase 1).

Everything the supervisor, the probes, the session sweep, and the catalog need
from a harness goes through :class:`HarnessClient`. The default implementation
shells out to the ``opencode`` CLI and reads its local HTTP API through
``opencode api``. Tests inject a fake client with the same surface, so no test
opens a socket.

Two reference-script behaviours are encoded here rather than in the callers:

* ``opencode api GET /api/model`` and every other API read is buffered to a
  temporary file and read back, never piped into another process: piping the
  catalog truncated it.
* The session list is returned whole and unsorted. Callers resolve the newest
  message themselves and never truncate the list with ``head``.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import logging
import os
import re
import signal
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import quote

OPENCODE_BIN = os.environ.get("OPENCODE_BIN", "opencode")

log = logging.getLogger("curator.harness")

# Tool names that are long-running foreground shell work (a test suite, a
# build, a linter). Only these get the long-tool stall exemption; a running
# subagent (``task``) is not a long tool.
SHELL_TOOL_NAMES = frozenset({"bash", "shell", "run", "execute", "exec"})

STRIP_ANSI = re.compile(r"\x1b\[[0-9;]*m")


@dataclass
class CommandResult:
    """One finished subprocess call."""

    command: list[str]
    returncode: int
    stdout: str
    stderr: str

    @property
    def output(self) -> str:
        return self.stdout + self.stderr


CommandRunner = Callable[..., CommandResult]


class SessionUnavailableError(RuntimeError):
    """The target session is not visible to the OpenCode server.

    Notifications are keyed by session id, never by a directory: this is a
    session problem, never a working-directory problem, and callers must not
    treat it as a cwd error.
    """

    def __init__(self, session_id: str, detail: str = "") -> None:
        self.session_id = str(session_id)
        message = f"session {self.session_id} is not available to the OpenCode server"
        if detail:
            message = f"{message}: {detail}"
        super().__init__(message)


# Not-found phrasings that, together with the session id itself present in
# the output, mean "the server does not see this session".
_NOT_FOUND_PHRASE = re.compile(
    r"not\s*found|does\s*not\s*exist|no\s+such|unknown",
    re.IGNORECASE,
)
_HTTP_404 = re.compile(r"\b404\b")


def _session_gone(output: str, session_id: str) -> bool:
    """True only when the output clearly says the server does not see this session.

    A session-gone verdict requires the session id itself present in the
    output AND a not-found phrase, or a 404 clearly tied to that session id
    (on the same line). A generic transport 404 that merely mentions
    "session", or a bare 404 near the word "session", is not a session-gone
    verdict: those stay transport failures.
    """
    text = output or ""
    needle = str(session_id or "").strip()
    if not needle:
        return False
    low_needle = needle.lower()
    if low_needle not in text.lower():
        return False
    if _NOT_FOUND_PHRASE.search(text):
        return True
    # A 404 counts only when it clearly refers to this session: on the same
    # line as the session id, never a bare 404 near the word "session".
    return any(
        low_needle in line.lower() and _HTTP_404.search(line) for line in text.splitlines()
    )


def _excerpt(output: str, limit: int = 200) -> str:
    """A bounded single-line excerpt of CLI output for error messages.

    Only the CLI's own error text is included, never environment values.
    """
    text = " ".join((output or "").split())
    if not text:
        return ""
    if len(text) > limit:
        text = text[: limit - 1] + "..."
    return f": {text}"


def _current_process_cwd() -> str:
    """The process working directory, or "" when it is gone (test seam)."""
    try:
        return os.getcwd()
    except OSError:
        return ""


_TEMP_CWD_LOCK = threading.Lock()
_TEMP_CWD = ""


def _stable_temp_cwd() -> str:
    """One reusable temp directory for synthetic deliveries (test seam).

    Created on first use and re-created if it disappears, so callers always
    get an existing directory without leaking one per delivery. An unusable
    temp root (for example a TMPDIR pointing at a nonexistent directory)
    raises a clear RuntimeError saying the runtime directory is unavailable:
    that is explicitly NOT a cwd or reminder-directory problem, and callers
    must not report it as one.
    """
    global _TEMP_CWD
    with _TEMP_CWD_LOCK:
        if not _TEMP_CWD or not os.path.isdir(_TEMP_CWD):
            try:
                _TEMP_CWD = tempfile.mkdtemp(prefix="curator-synthetic-cwd-")
            except OSError as exc:
                raise RuntimeError(
                    "the runtime temporary directory is unavailable "
                    f"({type(exc).__name__} while creating it; check the "
                    "configured temp root, e.g. TMPDIR); this is a "
                    "runtime-directory problem, not a cwd or "
                    "reminder-directory problem"
                ) from exc
        return _TEMP_CWD


SERVICE_JSON_PATH = Path(
    os.environ.get("OPENCODE_SERVICE_JSON", str(Path.home() / ".local/state/opencode/service.json"))
)
DIRECT_API_TIMEOUT_S = 20.0
_DIRECT_API_LOCK = threading.Lock()


class _ServiceGone(RuntimeError):
    """The opencode server process named by service.json no longer exists."""


class _ServiceAuthError(RuntimeError):
    """The server refused the request with 401 (password changed)."""


def _read_service_json(path: Path | None = None) -> dict[str, Any] | None:
    try:
        raw = json.loads((path or SERVICE_JSON_PATH).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return raw if isinstance(raw, dict) else None


def _service_address(service: dict[str, Any]) -> str:
    for key in ("url", "address", "baseURL", "base_url"):
        val = service.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip().rstrip("/")
    host = service.get("hostname") or service.get("host") or "127.0.0.1"
    port = service.get("port")
    if port is None:
        return ""
    try:
        return f"http://{host}:{int(port)}"
    except (TypeError, ValueError):
        return ""


def _service_password(service: dict[str, Any]) -> str:
    password = service.get("password")
    if password is None:
        password = service.get("token")
    return str(password) if password else ""


def _service_pid(service: dict[str, Any]) -> int | None:
    pid = service.get("pid")
    if pid is None:
        return None
    try:
        value = int(pid)
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def _process_alive(pid: int | None) -> bool:
    if pid is None:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _direct_http_once(method: str, url: str, password: str, *, body: bytes | None) -> CommandResult:
    """One HTTP call. Returns CommandResult; never logs the password."""
    request = urllib.request.Request(url, data=body, method=method.upper())
    request.add_header("Authorization", "Basic " + base64.b64encode(f"opencode:{password}".encode()).decode("ascii"))
    if body is not None:
        request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(request, timeout=DIRECT_API_TIMEOUT_S) as response:
            payload = response.read().decode("utf-8", "replace")
            return CommandResult(["opencode-direct", method.upper(), url], 0, payload, "")
    except urllib.error.HTTPError as exc:
        payload = exc.read().decode("utf-8", "replace")
        if exc.code == 401:
            raise _ServiceAuthError("401") from None
        # Preserve session-gone detection: body carries status/id text.
        text = payload or str(exc)
        return CommandResult(["opencode-direct", method.upper(), url], 1, text, f"HTTP {exc.code}")
    except (TimeoutError, OSError) as exc:
        # urllib timeout surfaces as socket.timeout (OSError) / TimeoutError.
        if isinstance(exc, TimeoutError) or "timed out" in str(exc).lower():
            raise RuntimeError("try again in a moment: opencode server answer was slow") from None
        raise


def _direct_api_result(method: str, path: str, *, body: dict[str, Any] | None = None) -> CommandResult | None:
    """Direct HTTP to the opencode server from service.json.

    Returns None when service.json is missing/unreadable so the caller uses the old way.
    Raises RuntimeError("try again in a moment...") on slow answers (never starts/replaces server).
    Raises _ServiceGone when the service process no longer exists.
    """
    service = _read_service_json()
    if not service:
        return None
    address = _service_address(service)
    if not address:
        return None
    password = _service_password(service)
    pid = _service_pid(service)
    url = address + path
    data = None if body is None else json.dumps(body, separators=(",", ":")).encode("utf-8")

    def _once() -> CommandResult:
        try:
            return _direct_http_once(method, url, password, body=data)
        except _ServiceAuthError:
            raise
        except RuntimeError:
            # slow answer: never start/replace server
            raise
        except (urllib.error.URLError, ConnectionError, OSError) as exc:
            # Connection refused / network error: see if server process is gone.
            if isinstance(exc, TimeoutError) or "timed out" in str(exc).lower():
                raise RuntimeError("try again in a moment: opencode server answer was slow") from None
            fresh = _read_service_json()
            fresh_pid = _service_pid(fresh) if fresh else pid
            if not _process_alive(fresh_pid):
                raise _ServiceGone("opencode service process is not running") from None
            if fresh and _service_address(fresh) and fresh_pid != pid:
                # Another caller brought the server back while this one was refused: ask the new one.
                try:
                    return _direct_http_once(method, _service_address(fresh) + path, _service_password(fresh), body=data)
                except (_ServiceAuthError, urllib.error.URLError, ConnectionError, OSError):
                    pass
            raise RuntimeError("try again in a moment: opencode server is not answering") from None

    try:
        return _once()
    except _ServiceAuthError:
        # Password changed (new server): re-read once and retry once.
        fresh = _read_service_json()
        if not fresh:
            raise _ServiceGone("opencode service process is not running") from None
        fresh_address = _service_address(fresh)
        fresh_password = _service_password(fresh)
        if not fresh_address:
            raise _ServiceGone("opencode service process is not running") from None
        fresh_url = fresh_address + path
        try:
            return _direct_http_once(method, fresh_url, fresh_password, body=data)
        except _ServiceAuthError:
            # Still refused after re-read: treat as gone/stale so caller may recover.
            fresh_pid = _service_pid(fresh)
            if not _process_alive(fresh_pid):
                raise _ServiceGone("opencode service process is not running") from None
            raise RuntimeError("try again in a moment: opencode server refused the request") from None
        except (urllib.error.URLError, ConnectionError, OSError) as exc:
            if isinstance(exc, TimeoutError) or "timed out" in str(exc).lower():
                raise RuntimeError("try again in a moment: opencode server answer was slow") from None
            fresh_pid = _service_pid(_read_service_json() or fresh)
            if not _process_alive(fresh_pid):
                raise _ServiceGone("opencode service process is not running") from None
            raise RuntimeError("try again in a moment: opencode server is not answering") from None


def _connection() -> tuple[list[str], dict[str, str]] | None:
    """Arguments and environment that connect an ``opencode`` command to the running service.

    Without them every command looks after the service itself: after three questions without an answer in
    time it kills the service and starts a new one. On a busy machine one slow answer ended all jobs at once
    (Dec 2026: 12 times in six days, up to 19 jobs). With them a command can only fail on its own.
    """
    service = _read_service_json()
    address = _service_address(service) if service else ""
    if not service or not address or not _process_alive(_service_pid(service)):
        return None
    return ["--server", address], {"OPENCODE_SERVER_PASSWORD": _service_password(service)}


#: The service is replaced only after this long without a single answer, and only by Curator.
SERVICE_SILENT_S = 180.0
_service_silence = {"since": 0.0}


def _service_answered() -> None:
    _service_silence["since"] = 0.0


def _service_kept_silent(now: Callable[[], float] = time.monotonic) -> None:
    """Note a question without an answer; end a service that has given none for ``SERVICE_SILENT_S``."""
    if not _service_silence["since"]:
        _service_silence["since"] = now()
    if now() - _service_silence["since"] < SERVICE_SILENT_S or not _DIRECT_API_LOCK.acquire(blocking=False):
        return
    try:
        pid = _service_pid(_read_service_json() or {})
        with contextlib.suppress(Exception):
            _direct_api_result("GET", "/api/info")
            _service_answered()  # it does answer: only the other question was slow
            return
        if pid is None or not _process_alive(pid):
            return
        log.error("the opencode service gave no answer for %d s and is replaced", SERVICE_SILENT_S)
        for number, wait_s in ((signal.SIGTERM, 5.0), (signal.SIGKILL, 5.0)):
            with contextlib.suppress(OSError):
                os.kill(pid, number)
            until = time.monotonic() + wait_s
            while _process_alive(pid) and time.monotonic() < until:
                time.sleep(0.1)
        _service_answered()
    finally:
        _DIRECT_API_LOCK.release()
    ensure_opencode_server()


def _renice_pid(pid: int | None, nice: int) -> None:
    if pid is None or pid <= 0:
        return
    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
        os.setpriority(os.PRIO_PROCESS, pid, nice)


def _service_shell(pid: int) -> str | None:
    """The shell a running service gives its commands; None when that cannot be read."""
    try:
        entries = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
    except OSError:
        return None
    return next((entry[6:].decode(errors="replace") for entry in entries if entry.startswith(b"SHELL=")), "")


def replace_unconfined_service() -> bool:
    """End a service that was started without the shell that confines the jobs; the next start has it."""
    pid = _service_pid(_read_service_json() or {})
    if not pid or not _process_alive(pid):
        return False
    shell = _service_shell(pid)
    if shell is None or shell == os.environ.get("SHELL", ""):
        return False
    log.error("the OpenCode service runs commands in %r, not in the shell that confines the jobs; it is replaced", shell)
    for sign in (signal.SIGTERM, signal.SIGKILL):
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.kill(pid, sign)
        for _ in range(50):
            if not _process_alive(pid):
                return True
            time.sleep(0.1)
    return not _process_alive(pid)


def ensure_opencode_server(*, binary: str = OPENCODE_BIN, timeout_s: float = 15.0) -> bool:
    """Start the shared opencode server at nice 0 if it is not already running.

    Returns True when a live server is known. Best-effort: never raises.
    """
    service = _read_service_json()
    pid = _service_pid(service) if service else None
    if service and _process_alive(pid):
        _renice_pid(pid, 0)
        return True
    with _DIRECT_API_LOCK:
        service = _read_service_json()
        pid = _service_pid(service) if service else None
        if service and _process_alive(pid):
            _renice_pid(pid, 0)
            return True
        try:
            proc = subprocess.Popen(
                [binary, "serve", "--service"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        except OSError:
            return False
        _renice_pid(proc.pid, 0)
    deadline = time.time() + max(0.0, timeout_s)
    while time.time() < deadline:
        service = _read_service_json()
        pid = _service_pid(service) if service else None
        if service and _process_alive(pid):
            _renice_pid(pid, 0)
            return True
        time.sleep(0.2)
    return False


def opencode_message_id(message_id: str) -> str:
    """The delivery id in the form OpenCode accepts: ``msg_`` and word characters.

    Deterministic, so a retry of one occurrence keeps one id and stays idempotent.
    """
    raw = str(message_id or "")
    if re.fullmatch(r"msg_[A-Za-z0-9]+", raw):
        return raw
    return "msg_" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:26]


def resolve_runtime_cwd(preferred: str | None = None) -> str:
    """An existing directory to run a synthetic delivery from, at send time.

    Notification delivery is keyed by session id, never by a directory: the
    ``cwd`` carried by a reminder or subscription is informational and may be
    stale (a host path absent in this container, a worktree moved or deleted
    after the subscription was created). This returns the first existing
    directory of: the preferred cwd, the Curator process working directory, a
    reusable temporary directory. The stale path is never echoed into logs.
    """
    candidate = str(preferred or "").strip()
    if candidate and os.path.isdir(candidate):
        return candidate
    process_cwd = _current_process_cwd()
    if process_cwd and os.path.isdir(process_cwd):
        if candidate:
            log.warning(
                "synthetic delivery cwd is not usable; falling back to the process working directory"
            )
        return process_cwd
    if candidate:
        log.warning("synthetic delivery cwd is not usable; falling back to a temporary directory")
    return _stable_temp_cwd()


def _kill_process_group(proc: subprocess.Popen[str]) -> None:
    """Kill the whole process group, escalating SIGTERM -> SIGKILL.

    A child started with ``start_new_session=True`` is its own process-group
    leader, so signalling the group reaps the child and any grandchildren it
    forked (an opencode child holding a llama-server slot, for example) instead
    of leaving orphans behind.
    """
    try:
        pgid = os.getpgid(proc.pid)
    except ProcessLookupError:
        return  # already gone
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            return  # nothing left to kill
        try:
            proc.wait(timeout=2.0)
            return  # reaped cleanly
        except subprocess.TimeoutExpired:
            continue  # escalate to the next signal
    with contextlib.suppress(ProcessLookupError):
        proc.kill()


def _job_env(env: dict[str, str] | None = None) -> dict[str, str]:
    """Build environment for job subprocesses: disable daemons, lower priority.

    If ``env`` is provided, it is used as the base environment (not merged with
    os.environ). Only the daemon settings are added on top. If ``env`` is None,
    os.environ is inherited as the base.
    """
    base = dict(env) if env is not None else os.environ.copy()
    # Disable Gradle daemon (idle daemon used 4 GB in production)
    # Also disable Kotlin daemon via GRADLE_OPTS since KOTLIN_DAEMON_ENABLED
    # is not a recognized setting.
    gradle_opts = base.get("GRADLE_OPTS", "")
    base["GRADLE_OPTS"] = (
        "-Dorg.gradle.daemon=false "
        "-Dkotlin.compiler.execution.strategy=in-process "
        + gradle_opts
    ).strip()
    return base


def _feed_prompt(proc: subprocess.Popen, prompt: str) -> None:
    """Write the whole prompt to the worker's stdin and close it, so the worker sees its end."""
    if proc.stdin is None:
        return
    # A worker that already exited leaves a closed pipe; its exit code tells the story.
    with contextlib.suppress(OSError, ValueError), proc.stdin:
        proc.stdin.write(prompt)


def _nice_process(proc: subprocess.Popen[Any]) -> None:
    """Lower the process priority to nice 10, ignoring errors.

    Replaces the unsafe preexec_fn=os.nice(10) which can deadlock in a
    threaded server after fork. This is called immediately after Popen.
    """
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.setpriority(os.PRIO_PGRP, proc.pid, 10)


def subprocess_runner(
    argv: list[str],
    *,
    cwd: str | None = None,
    timeout: float | None = None,
    stdin_text: str | None = None,
    env: dict[str, str] | None = None,
    to_file: bool = False,
) -> CommandResult:
    """Run a command in the foreground and capture its output.

    ``to_file`` buffers stdout to a temporary file and reads it back, which is
    how the OpenCode catalog must be read (a pipe truncates the response).
    ``stdin_text`` feeds the child's stdin exactly; without it stdin is closed.

    The child is spawned with ``start_new_session=True`` (POSIX), so on
    ``TimeoutExpired`` the entire process group is killed (SIGTERM then
    SIGKILL) instead of leaving orphaned children holding a llama-server slot.
    Job subprocesses run at nice 10 (below API) with daemons disabled.

    Note: subprocess_runner starts the agent program itself (OpenCode, PI).
    It must NOT route commands through the confine wrapper: a confined agent
    could not save its session under ~/.local/share/opencode or ~/.pi and
    every job would stop.  Only the shell commands the agent runs are
    confined, through SHELL (see opencode_setup.install_confine_shell).
    """
    job_env = _job_env(env)
    if to_file:
        with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as handle:
            proc = subprocess.Popen(
                argv,
                cwd=cwd,
                stdin=subprocess.DEVNULL if stdin_text is None else subprocess.PIPE,
                stdout=handle,
                stderr=subprocess.PIPE,
                text=True, errors="replace",
                env=job_env,
                start_new_session=True,
            )
            _nice_process(proc)
            try:
                _unused_stdout, stderr = proc.communicate(input=stdin_text, timeout=timeout)
            except subprocess.TimeoutExpired:
                _kill_process_group(proc)
                proc.communicate()
                raise
            handle.seek(0)
            stdout = handle.read()
        return CommandResult(list(argv), proc.returncode, stdout, stderr or "")
    with tempfile.TemporaryFile() as told:
        proc = subprocess.Popen(
            argv,
            cwd=cwd,
            stdin=subprocess.DEVNULL if stdin_text is None else subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=told,
            text=True, errors="replace",
            env=job_env,
            start_new_session=True,
        )
        _nice_process(proc)
        if argv[1:2] == ["run"]:
            _end_when_refused(proc, told.fileno(), lambda: _kill_process_group(proc))
        try:
            stdout, _unused_stderr = proc.communicate(input=stdin_text, timeout=timeout)
        except subprocess.TimeoutExpired:
            _kill_process_group(proc)
            proc.communicate()
            raise
        told.seek(0)
        stderr = told.read().decode("utf-8", "replace")
    return CommandResult(list(argv), proc.returncode, stdout or "", stderr)


#: OpenCode asks a provider that refuses eleven times, for two minutes and more, and has no setting for it.
#: 350 runs lost 25 hours that way in two days (Dec 2026). Twice again helps over a hiccup; after that the
#: next model does the work.
_REFUSED_AGAIN = re.compile(r"retrying \(attempt (\d+)\)")
REFUSALS_BEFORE_NEXT = 3
_REFUSAL_POLL_S = 1.0


def refused_for_good(output: str) -> bool:
    """True when the last thing a run said is that its provider refused once more."""
    lines = [line for line in STRIP_ANSI.sub("", output).splitlines() if line.strip()]
    said = _REFUSED_AGAIN.search(lines[-1]) if lines else None
    return said is not None and int(said.group(1)) >= REFUSALS_BEFORE_NEXT


def _end_when_refused(proc: subprocess.Popen[Any], output_fd: int, end: Callable[[], None]) -> None:
    """Watch what a run writes to a file, and call ``end`` once its provider refuses for good."""
    fd = os.dup(output_fd)
    begun_at = os.fstat(fd).st_size

    def watch() -> None:
        try:
            while proc.poll() is None:
                size = os.fstat(fd).st_size
                start = max(begun_at, size - 4096)
                if size > start and refused_for_good(os.pread(fd, size - start, start).decode("utf-8", "replace")):
                    end()
                    return
                time.sleep(_REFUSAL_POLL_S)
        finally:
            os.close(fd)

    threading.Thread(target=watch, name="refusal-watch", daemon=True).start()


class RunHandle:
    """A launched harness run: the client process plus its server session."""

    def __init__(self, proc: subprocess.Popen[str], log_path: str | None = None) -> None:
        self.proc = proc
        self.log_path = log_path
        self.pgid: int | None = proc.pid
        with contextlib.suppress(ProcessLookupError, PermissionError):
            self.pgid = os.getpgid(proc.pid)

    def poll(self) -> int | None:
        return self.proc.poll()

    def wait(self, timeout: float | None = None) -> int:
        return self.proc.wait(timeout=timeout)

    def terminate(self, grace_s: float = 10.0) -> None:
        """Interrupt the whole process group, escalating until it is gone.

        Killing the client alone leaves the server session alive, so the signal
        goes to the process group. A process that ignores SIGINT is escalated
        to SIGTERM and then SIGKILL, and each step waits a bounded grace so the
        caller never blocks on a process that will not die.
        """
        if self.proc.poll() is not None:
            return
        group = self.pgid or self.proc.pid
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(group, sig)
            except (ProcessLookupError, PermissionError, OSError):
                with contextlib.suppress(ProcessLookupError):
                    if sig is signal.SIGKILL:
                        self.proc.kill()
                    else:
                        self.proc.terminate()
            try:
                self.proc.wait(timeout=grace_s)
                return
            except subprocess.TimeoutExpired:
                continue


class HarnessClient(Protocol):
    """The transport the curator uses to drive one native harness."""

    def api_get(self, path: str, *, cwd: str) -> Any: ...

    def api_post(self, path: str, *, cwd: str) -> Any: ...

    def list_sessions(self, *, cwd: str) -> list[dict[str, Any]]: ...

    def session_detail(self, session_id: str, *, cwd: str) -> dict[str, Any] | None: ...

    def last_message(self, session_id: str, *, cwd: str) -> dict[str, Any] | None: ...

    def running_background_shells(self, session_id: str, *, cwd: str) -> list[dict[str, Any]]: ...

    def interrupt_session(self, session_id: str, *, cwd: str) -> bool: ...

    def delete_session(self, session_id: str, *, cwd: str) -> bool: ...

    def probe(
        self, model: str, prompt: str, *, cwd: str, timeout: float, session_id: str | None = None
    ) -> CommandResult: ...

    def run(
        self, model: str, prompt: str, *, cwd: str, log_path: str | None = None, session_id: str | None = None
    ) -> RunHandle: ...

    def sessions_in_worktree(self, worktree: str, *, cwd: str | None = None) -> list[dict[str, Any]]: ...


#: Event types that carry the model's own output. A step starting is not
#: output: a provider that never streams still starts steps.
_OUTPUT_EVENT_SUFFIXES = (".delta", ".ended", ".called", ".success", ".failed", ".progress")


def event_activity(event: dict[str, Any]) -> str | None:
    """The session a streamed event shows output for, else None."""
    kind = str(event.get("type") or "")
    if not kind.startswith("session.") or not kind.endswith(_OUTPUT_EVENT_SUFFIXES):
        return None
    data = event.get("data")
    if not isinstance(data, dict):
        return None
    sid = data.get("sessionID")
    return str(sid) if sid else None


#: A model that says nothing for this long is not going to: of 80,000 answers (Dec 2026) 99.5 % began
#: within two minutes, while runs without a first word sat there until their time was over.
FIRST_WORD_S = 180.0
_FIRST_WORD_POLL_S = 5.0
#: Reads as a provider without room (probes.classify_output), so the next model starts at once.
SILENT_MODEL = f"Model capacity is limited: no word from it for {FIRST_WORD_S:.0f} seconds"


class EventActivity:
    """When each session last streamed output, from ``opencode api GET /api/event``.

    OpenCode 2.x stores a reasoning part as empty text until the step ends,
    so a model thinking for minutes looks idle to anything reading stored
    messages. The watchdog interrupted such a worker mid-thought twice in a
    row (Dec 2026). The event stream carries every reasoning delta live.
    """

    def __init__(self, binary: str, clock: Callable[[], float] = time.time) -> None:
        self.binary = binary
        self.clock = clock
        self._seen: dict[str, float] = {}
        #: Sessions whose model has been asked and has not said a word since, and since when.
        self._asked: dict[str, float] = {}
        self._tools: dict[str, int] = {}
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._proc: subprocess.Popen[str] | None = None
        self._stop = threading.Event()

    def feed_line(self, line: str) -> None:
        if not line.startswith("data:"):
            return
        try:
            event = json.loads(line[5:])
        except ValueError:
            return
        if isinstance(event, dict):
            sid = event_activity(event)
            with self._lock:
                if sid:
                    self._seen[sid] = self.clock()
                self._follow(event)

    def _follow(self, event: dict[str, Any]) -> None:
        """Whose turn it is. ``step.started`` is only told with the first word, so it cannot start the clock."""
        kind, data = str(event.get("type") or ""), event.get("data")
        sid = str(data.get("sessionID") or "") if isinstance(data, dict) else ""
        if not sid or not kind.startswith("session."):
            return
        what = kind.removeprefix("session.")
        if what == "execution.started":
            self._tools[sid] = 0
            self._asked[sid] = self.clock()
        elif what.startswith("execution."):
            self._asked.pop(sid, None)
            self._tools.pop(sid, None)
        elif sid not in self._tools:
            return  # its start was not seen: say nothing about it
        elif what == "tool.called":
            self._tools[sid] += 1
            self._asked.pop(sid, None)
        elif what in ("tool.success", "tool.failed"):
            self._tools[sid] = max(0, self._tools[sid] - 1)
            if not self._tools[sid]:
                self._asked[sid] = self.clock()
        elif what in ("step.ended", "compaction.ended"):
            if not self._tools[sid]:
                self._asked[sid] = self.clock()
        elif what.startswith(("step.", "reasoning.", "text.", "tool.", "compaction.")):
            self._asked.pop(sid, None)

    def waiting(self, longer_than: float) -> set[str]:
        """The sessions whose model has said nothing for longer than this."""
        self._ensure_running()
        with self._lock:
            now = self.clock()
            return {sid for sid, asked in self._asked.items() if now - asked > longer_than}

    def last(self, session_id: str) -> float | None:
        self._ensure_running()
        with self._lock:
            return self._seen.get(session_id)

    def stop(self) -> None:
        """Stop the event stream and its reader thread, closing the pipe.

        The thread is a daemon, but a long-lived service must not leak its
        ``opencode api GET /api/event`` subprocess and stdout pipe per restart.
        """
        self._stop.set()
        proc = self._proc
        if proc is not None:
            with contextlib.suppress(Exception):
                proc.kill()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=5.0)

    def _ensure_running(self) -> None:
        if self._stop.is_set():
            return
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._read, name="opencode-events", daemon=True)
        self._thread.start()

    def _read(self) -> None:
        service = _read_service_json()
        if not service:
            # Old way: no service.json.
            self._read_via_cli()
            return
        while not self._stop.is_set():
            service = _read_service_json()
            if not service:
                self._stop.wait(5)
                continue
            address = _service_address(service)
            if not address:
                self._stop.wait(5)
                continue
            password = _service_password(service)
            url = address + "/api/event"
            request = urllib.request.Request(url, method="GET")
            request.add_header("Authorization", "Basic " + base64.b64encode(f"opencode:{password}".encode()).decode("ascii"))
            request.add_header("Accept", "text/event-stream")
            try:
                response = urllib.request.urlopen(request, timeout=DIRECT_API_TIMEOUT_S)
            except urllib.error.HTTPError as exc:
                if exc.code == 401:
                    # Re-read once (new server / new password), then retry.
                    fresh = _read_service_json()
                    if fresh and _service_address(fresh):
                        address = _service_address(fresh)
                        password = _service_password(fresh)
                        request = urllib.request.Request(address + "/api/event", method="GET")
                        request.add_header("Authorization", "Basic " + base64.b64encode(f"opencode:{password}".encode()).decode("ascii"))
                        request.add_header("Accept", "text/event-stream")
                        try:
                            response = urllib.request.urlopen(request, timeout=DIRECT_API_TIMEOUT_S)
                        except Exception:
                            self._stop.wait(5)
                            continue
                    else:
                        self._stop.wait(5)
                        continue
                else:
                    self._stop.wait(5)
                    continue
            except Exception:
                self._stop.wait(5)  # connecting failed: try again in a moment
                continue
            # Connected: allow long quiet periods (thinking) without dropping the stream.
            with contextlib.suppress(Exception):
                sock = response.fp.raw._sock  # type: ignore[attr-defined]
                sock.settimeout(120.0)
            self._proc = None
            try:
                while not self._stop.is_set():
                    try:
                        line = response.readline()
                    except (TimeoutError, OSError):
                        break
                    if not line:
                        break
                    if isinstance(line, bytes):
                        line = line.decode("utf-8", "replace")
                    self.feed_line(line.strip())
            finally:
                with contextlib.suppress(Exception):
                    response.close()
            # Stream cut: go on at once when the server lives; wait only when connecting fails.
            service = _read_service_json()
            pid = _service_pid(service) if service else None
            if not _process_alive(pid):
                with self._lock:  # server is gone: nothing more will be heard until it returns
                    self._asked.clear()
                    self._tools.clear()
                self._stop.wait(5)

    def _read_via_cli(self) -> None:
        try:
            proc = subprocess.Popen(
                [self.binary, "api", "GET", "/api/event"],
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                text=True, errors="replace", bufsize=1,
            )
        except OSError:
            self._stop.wait(30)  # evidence only; the next read starts it again
            return
        self._proc = proc
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                if self._stop.is_set():
                    break
                self.feed_line(line.strip())
        finally:
            with contextlib.suppress(Exception):
                proc.kill()
            with self._lock:  # what is said from now on is not heard: nobody is known to be silent
                self._asked.clear()
                self._tools.clear()
            self._stop.wait(5)  # the stream ended: do not spin while the server restarts


#: OpenCode now and then answers a session list with nothing at all.
# A summary by a free model can take minutes; giving up means a new session.
COMPACT_TIMEOUT_S = 240.0
COMPACT_POLL_S = 3.0
#: Without a limit OpenCode answers with the newest 50 only, and older ones were never cleaned up.
SESSION_LIST_LIMIT = 5000
SESSION_LIST_TRIES = 3
SESSION_LIST_WAIT_S = 1.0


class OpenCodeClient:
    """OpenCode CLI transport, as used by the reference runner."""

    def __init__(self, runner: CommandRunner = subprocess_runner, binary: str = OPENCODE_BIN) -> None:
        self.runner = runner
        self.binary = binary
        self.events = EventActivity(binary)

    def last_activity(self, session_id: str) -> float | None:
        """When the session last streamed output (reasoning, text or a tool), if seen."""
        return self.events.last(session_id)

    def close(self) -> None:
        """Release the event-stream subprocess and thread (service shutdown)."""
        self.events.stop()

    # ------------------------------------------------------------------ api io
    def _cli_api(self, method: str, path: str, *, cwd: str, body: dict[str, Any] | None) -> CommandResult:
        argv = [self.binary, "api", method.upper(), path]
        if body is not None:
            argv += ["--data", json.dumps(body, separators=(",", ":"))]
        return self.runner(argv, cwd=cwd, to_file=True, timeout=60.0)

    def _cli_api_once(self, method: str, path: str, *, cwd: str, body: dict[str, Any] | None) -> CommandResult:
        with _DIRECT_API_LOCK:
            # Another caller may have already brought the service back.
            service = _read_service_json()
            if service and _process_alive(_service_pid(service)):
                try:
                    direct = _direct_api_result(method, path, body=body)
                except (_ServiceGone, _ServiceAuthError):
                    direct = None
                except RuntimeError:
                    raise
                if direct is not None:
                    return direct
            return self._cli_api(method, path, cwd=cwd, body=body)

    def _direct_or_cli(self, method: str, path: str, *, cwd: str, body: dict[str, Any] | None) -> CommandResult:
        try:
            direct = _direct_api_result(method, path, body=body)
            _service_answered()
        except _ServiceGone:
            # The process from service.json does not exist any more: use the program once, guarded by a lock.
            return self._cli_api_once(method, path, cwd=cwd, body=body)
        except RuntimeError:
            # Slow answer / temporary refusal: try again in a moment.
            _service_kept_silent()
            raise
        if direct is not None:
            return direct
        # service.json missing or cannot be read: the old way.
        return self._cli_api(method, path, cwd=cwd, body=body)

    def api_get(self, path: str, *, cwd: str) -> Any:
        result = self._direct_or_cli("GET", path, cwd=cwd, body=None)
        return parse_api_json(result.stdout)

    def api_post(self, path: str, *, cwd: str, body: dict[str, Any] | None = None) -> Any:
        """POST through the server API. ``body`` is sent as compact JSON."""
        return parse_api_json(self._api_post_raw(path, cwd=cwd, body=body).stdout)

    def _api_post_raw(
        self, path: str, *, cwd: str, body: dict[str, Any] | None = None
    ) -> CommandResult:
        """The raw result, so the delivery path can inspect the exit code."""
        return self._direct_or_cli("POST", path, cwd=cwd, body=body)

    def send_synthetic_message(
        self,
        session_id: str,
        *,
        cwd: str | None = None,
        text: str,
        message_id: str,
        description: str = "Curator reminder",
        metadata: dict[str, Any] | None = None,
        delivery: str = "queue",
        resume: bool = True,
    ) -> Any:
        """Deliver one message into a live session via the synthetic API.

        Only the session id is required: delivery is keyed by session, never
        by a directory. ``cwd`` is informational and may be stale, absent, or
        moved; :func:`resolve_runtime_cwd` picks an existing runtime directory
        at send time, so a stale cwd can never fail the delivery here.
        ``delivery`` maps ``follow_up`` to ``queue`` (OpenCode accepts steer
        and queue); ``message_id`` is deterministic per occurrence so a retry
        of the same occurrence is idempotent. A session the server does not
        see raises :class:`SessionUnavailableError`, distinct from any
        directory failure.
        """
        if not str(session_id or "").strip():
            raise ValueError("a session id is required to send a synthetic message")
        if delivery == "follow_up":
            delivery = "queue"
        body = {
            "id": opencode_message_id(message_id),
            "text": text,
            "description": description,
            "metadata": metadata or {},
            "delivery": delivery,
            "resume": bool(resume),
        }
        result = self._api_post_raw(
            f"/api/session/{quote(session_id, safe='')}/synthetic",
            cwd=resolve_runtime_cwd(cwd),
            body=body,
        )
        if result.returncode == 0:
            return parse_api_json(result.stdout)
        output = f"{result.stdout}\n{result.stderr}".strip()
        if _session_gone(output, str(session_id)):
            raise SessionUnavailableError(str(session_id), _excerpt(output))
        raise RuntimeError(
            f"synthetic message to session {session_id} failed "
            f"(exit {result.returncode}){_excerpt(output)}"
        )

    def list_sessions(self, *, cwd: str) -> list[dict[str, Any]]:
        """Every session. An answer without a list is asked again, then an error:
        it must never read as "nobody is working here"."""
        for attempt in range(SESSION_LIST_TRIES):
            if attempt:
                time.sleep(SESSION_LIST_WAIT_S)
            data = self.api_get(f"/api/session?limit={SESSION_LIST_LIMIT}", cwd=cwd)
            if isinstance(data, dict):
                data = data.get("data")
            if isinstance(data, list):
                return [row for row in data if isinstance(row, dict)]
        raise RuntimeError(f"OpenCode gave no session list in {SESSION_LIST_TRIES} tries")

    def session_detail(self, session_id: str, *, cwd: str) -> dict[str, Any] | None:
        data = self.api_get(f"/api/session/{session_id}", cwd=cwd)
        if isinstance(data, dict):
            data = data.get("data") or data
        return data if isinstance(data, dict) else None

    def last_message(self, session_id: str, *, cwd: str) -> dict[str, Any] | None:
        data = self.api_get(f"/api/session/{session_id}/message?limit=1", cwd=cwd)
        return newest_message(data)

    def recent_messages(self, session_id: str, *, cwd: str, limit: int = 40) -> list[dict[str, Any]]:
        """The session's newest ``limit`` messages (OpenCode allows at most 200): evidence for loop detection."""
        try:
            data = self.api_get(f"/api/session/{session_id}/message?limit={int(limit)}", cwd=cwd)
        except Exception:  # evidence only; never fail the watchdog
            return []
        if isinstance(data, dict):
            data = data.get("data") or []
        return [row for row in data if isinstance(row, dict)] if isinstance(data, list) else []

    def all_messages(self, session_id: str, *, cwd: str) -> list[dict[str, Any]]:
        """The whole session, oldest first, however long it is."""
        path = f"/api/session/{quote(session_id, safe='')}/message?limit=200"
        rows: list[dict[str, Any]] = []
        query = "&order=asc"
        for _page in range(200):
            data = self.api_get(path + query, cwd=cwd)
            page = data.get("data") if isinstance(data, dict) else data
            if not isinstance(page, list) or not page:
                break
            rows.extend(row for row in page if isinstance(row, dict))
            following = (data.get("cursor") or {}).get("next") if isinstance(data, dict) else None
            if not following:
                break
            query = f"&cursor={quote(str(following), safe='')}"
        return rows

    def session_tokens(self, session_id: str, *, cwd: str) -> int | None:
        """How many tokens the session's live context holds, or None when unknown."""
        try:
            data = self.api_get(f"/api/experimental/session/{quote(session_id, safe='')}/context/usage", cwd=cwd)
            total = (data.get("data") or {}).get("estimatedTotal")
            return int(total) if total is not None else None
        except Exception:  # an older OpenCode has no such call: unknown, not empty
            return None

    def compacted_copy(
        self, session_id: str, model: str, *, cwd: str, timeout: float = COMPACT_TIMEOUT_S
    ) -> str:
        """A copy of the session, compacted by ``model``. "" when that did not work.

        The original is not touched: a model with a small limit works in the
        copy, and nothing is lost for the others.
        """
        provider, _, model_id = model.partition("/")
        copy = self.api_post(f"/api/session/{quote(session_id, safe='')}/fork", cwd=cwd, body={})
        info = (copy.get("data") or copy) if isinstance(copy, dict) else {}
        copy_id = str(info.get("id") or "")
        if not copy_id or copy_id == session_id:
            return ""
        base = f"/api/session/{quote(copy_id, safe='')}"
        compacted = False
        try:
            if self._api_post_raw(
                f"{base}/model", cwd=cwd, body={"model": {"id": model_id, "providerID": provider}}
            ).returncode == 0 and self._api_post_raw(f"{base}/compact", cwd=cwd, body={}).returncode == 0:
                deadline = time.monotonic() + timeout
                while time.monotonic() < deadline:
                    time.sleep(COMPACT_POLL_S)
                    states = [
                        str(row.get("status")) for row in self.recent_messages(copy_id, cwd=cwd, limit=5)
                        if row.get("type") == "compaction"
                    ]
                    if states and states[0] != "running":
                        compacted = states[0] == "completed"
                        break
        finally:
            # OpenCode goes on working by itself after a compaction, with nobody
            # watching. The copy is only wanted once the next model is started in it.
            self.interrupt_session(copy_id, cwd=cwd)
            if not compacted:
                self.delete_session(copy_id, cwd=cwd)
        return copy_id if compacted else ""

    def running_background_shells(self, session_id: str, *, cwd: str) -> list[dict[str, Any]]:
        """Background shell jobs still running for this session (and its subagents).

        OpenCode 2.x runs a long command (a test suite, a build) as a background
        job: the worker ends its turn and waits for the result, so the session
        shows no running tool part and no new content while the job runs. An
        older OpenCode without the jobs API answers with an error: no jobs.
        """
        try:
            data = self.api_get(
                f"/api/experimental/job?sessionID={session_id}&kind=shell&status=running&descendants=true",
                cwd=cwd,
            )
        except Exception:
            return []
        if isinstance(data, dict):
            data = data.get("data") or []
        if not isinstance(data, list):
            return []
        return [
            job for job in data
            if isinstance(job, dict) and job.get("kind", "shell") == "shell" and job.get("status") == "running"
        ]

    def last_cutoff_command(self, session_id: str, *, cwd: str) -> str:
        """Best-effort name of the shell command cut off when the server died."""
        try:
            messages = self.recent_messages(session_id, cwd=cwd, limit=10)
        except Exception:
            return ""
        for msg in reversed(messages):
            parts = msg.get("parts")
            if not isinstance(parts, list):
                info = msg.get("info")
                if isinstance(info, dict) and isinstance(info.get("parts"), list):
                    parts = info.get("parts")
            if not isinstance(parts, list):
                continue
            for part in reversed(parts):
                if not isinstance(part, dict) or str(part.get("type") or "") != "tool":
                    continue
                tool = str(part.get("tool") or part.get("name") or "")
                if tool not in SHELL_TOOL_NAMES:
                    continue
                state = part.get("state")
                if not isinstance(state, dict):
                    continue
                status = str(state.get("status") or "")
                if status not in {"running", "pending", "started"}:
                    continue
                inp = state.get("input")
                if isinstance(inp, dict):
                    cmd = inp.get("command") or inp.get("cmd") or inp.get("script")
                    if isinstance(cmd, str) and cmd.strip():
                        return " ".join(cmd.strip().split())[:300]
                cmd = state.get("command")
                if isinstance(cmd, str) and cmd.strip():
                    return " ".join(cmd.strip().split())[:300]
        return ""

    def interrupt_session(self, session_id: str, *, cwd: str) -> bool:
        path = f"/api/session/{session_id}/interrupt"
        if _connection():
            try:
                return self._direct_or_cli("POST", path, cwd=cwd, body=None).returncode == 0
            except RuntimeError:
                return False
        return self.runner([self.binary, "api", "POST", path], cwd=cwd, timeout=60.0).returncode == 0

    def delete_session(self, session_id: str, *, cwd: str) -> bool:
        if _connection():
            try:
                path = f"/api/session/{quote(session_id, safe='')}"
                return self._direct_or_cli("DELETE", path, cwd=cwd, body=None).returncode == 0
            except RuntimeError:
                return False
        result = self.runner([self.binary, "session", "delete", session_id], cwd=cwd, timeout=60.0)
        return result.returncode == 0

    def probe(
        self, model: str, prompt: str, *, cwd: str, timeout: float, session_id: str | None = None
    ) -> CommandResult:
        begun = time.time()
        over = threading.Event()
        silent = self._end_when_silent(model, session_id, cwd, begun, over)
        try:
            to, secret = _connection() or ([], {})
            result = self.runner(
                [self.binary, "run", *to, "--auto", "-m", model, *(["-s", session_id] if session_id else [])],
                cwd=cwd,
                stdin_text=prompt,
                timeout=timeout,
                **({"env": {**os.environ, **secret}} if secret else {}),
            )
            if silent.is_set():
                return CommandResult(result.command, result.returncode or 1, result.stdout, SILENT_MODEL)
            if result.returncode != 0 and refused_for_good(result.stderr):
                self._end_what_began(begun, session_id, cwd)
            return result
        except subprocess.TimeoutExpired:
            # Only the client is gone. The service works on, asks its model again every few minutes
            # and even goes on after a restart: five given-up reviews kept loading other local
            # models in front of the household for hours (Dec 2026).
            self._end_what_began(begun, session_id, cwd)
            raise
        finally:
            over.set()

    def _end_when_silent(
        self, model: str, session_id: str | None, cwd: str, begun: float, over: threading.Event,
        ended: Callable[[], None] = lambda: None,
    ) -> threading.Event:
        """Stop the run once its model has not said a word for ``FIRST_WORD_S``; the event says so.

        A local model may have to wait until a card is free, so it is left alone.
        """
        silent = threading.Event()
        if model.startswith("alpaca-local/"):
            return silent
        self.events.waiting(0.0)  # listen from the start

        def watch() -> None:
            while not over.wait(_FIRST_WORD_POLL_S):
                with contextlib.suppress(Exception):
                    waiting = self.events.waiting(FIRST_WORD_S)
                    if not session_id and waiting:
                        waiting &= {
                            str(row.get("id")) for row in self.sessions_in_worktree(cwd)
                            if (session_created(row) or 0.0) >= begun - 1.0
                        }
                    ours = session_id if session_id in waiting else next(iter(waiting), None) if not session_id else None
                    if ours and not over.is_set():
                        silent.set()
                        ended()
                        self.interrupt_session(ours, cwd=cwd)  # the run ends with it
                        return

        threading.Thread(target=watch, name="first-word-watch", daemon=True).start()
        return silent

    def _end_what_began(self, begun: float, session_id: str | None, cwd: str) -> None:
        with contextlib.suppress(Exception):
            ended = [session_id] if session_id else [
                str(row["id"]) for row in self.sessions_in_worktree(cwd)
                if row.get("id") and (session_created(row) or 0.0) >= begun - 1.0
            ]
            for one in ended:
                self.interrupt_session(one, cwd=cwd)

    def run(
        self, model: str, prompt: str, *, cwd: str, log_path: str | None = None, session_id: str | None = None
    ) -> RunHandle:
        from .opencode_setup import keep_confine_shell

        with contextlib.suppress(OSError):
            keep_confine_shell()
        to, secret = _connection() or ([], {})
        argv = [self.binary, "run", *to, "--auto", "-m", model]
        if session_id:
            # Continue an existing session on this model (throttle rotation).
            argv += ["-s", session_id]
        job_env = {**_job_env(), **secret}
        begun = time.time()
        # Readable too: the watch for refusals reads what the run says.
        with open(log_path, "a+b") if log_path else contextlib.nullcontext(subprocess.DEVNULL) as handle:
            proc = subprocess.Popen(
                argv,
                cwd=cwd,
                stdin=subprocess.PIPE,
                stdout=handle,
                stderr=subprocess.STDOUT,
                text=True, errors="replace",
                start_new_session=True,
                env=job_env,
            )
            _nice_process(proc)  # below the API server
            if not isinstance(handle, int):

                def end() -> None:
                    # The client alone is not enough: the service would go on asking.
                    self._end_what_began(begun, session_id, cwd)
                    _kill_process_group(proc)

                _end_when_refused(proc, handle.fileno(), end)
            # Hand the prompt over beside the run: a worker that is slow to start
            # must neither lose part of a long prompt nor hold up the supervisor.
            threading.Thread(target=_feed_prompt, args=(proc, prompt), daemon=True).start()

            over = threading.Event()

            def said_nothing() -> None:
                if log_path:
                    with open(log_path, "a", encoding="utf-8") as log:
                        log.write(f"\n{SILENT_MODEL}\n")

            self._end_when_silent(model, session_id, cwd, begun, over, said_nothing)
            threading.Thread(target=lambda: (proc.wait(), over.set()), name="run-over", daemon=True).start()
        return RunHandle(proc, log_path)

    def sessions_in_worktree(self, worktree: str, *, cwd: str | None = None) -> list[dict[str, Any]]:
        sessions = self.list_sessions(cwd=cwd or worktree)
        return [row for row in sessions if session_directory(row) == canonical(worktree)]


def parse_api_json(stdout: str) -> Any:
    """Parse API output, ignoring the CLI's incidental banner lines."""
    text = STRIP_ANSI.sub("", stdout or "").strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        for line in reversed(text.splitlines()):
            line = line.strip()
            if line.startswith(("{", "[")):
                try:
                    return json.loads(line)
                except json.JSONDecodeError:
                    continue
    return None


def canonical(path: str) -> str:
    """Canonical directory form, matching the harness's ``pwd -P``."""
    try:
        return os.path.realpath(str(Path(path).expanduser()))
    except OSError:
        return str(path)


def session_directory(raw: dict[str, Any]) -> str:
    """Canonical directory of a session record, or empty when unknown."""
    location = raw.get("location") or {}
    directory = location.get("directory") or raw.get("directory") or ""
    return canonical(directory) if directory else ""


def session_updated(raw: dict[str, Any]) -> float | None:
    """Session update time in epoch seconds (the API reports milliseconds)."""
    moment = raw.get("time") or {}
    updated = moment.get("updated") or moment.get("created") or 0
    return float(updated) / 1000.0 if updated else None


def session_created(raw: dict[str, Any]) -> float | None:
    """When a harness session was created, in epoch seconds, if it says."""
    created = (raw.get("time") or {}).get("created")
    try:
        return float(created) / 1000.0 if created else None
    except (TypeError, ValueError):
        return None


def session_id(raw: dict[str, Any]) -> str:
    return str(raw.get("id") or "")


def message_parts(message: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Parts of one message, from either the array or wrapped response shape."""
    if not isinstance(message, dict):
        return []
    parts = message.get("parts")
    if parts is None:
        parts = message.get("content")
    return [part for part in (parts or []) if isinstance(part, dict)]


def newest_message(data: Any) -> dict[str, Any] | None:
    """Newest message of a ``message?limit=1`` response."""
    if isinstance(data, dict):
        data = data.get("data") or []
    if not isinstance(data, list) or not data:
        return None
    return data[-1] if isinstance(data[-1], dict) else None


def part_text_size(part: dict[str, Any]) -> int:
    """Combined size of one part's text, reasoning, and tool input/output."""
    size = len(str(part.get("text") or ""))
    size += len(str(part.get("reasoning") or ""))
    state = part.get("state") or {}
    size += len(json.dumps(state.get("input") or "", default=str))
    size += len(json.dumps(state.get("output") or "", default=str))
    return size


def message_fingerprint(message: dict[str, Any] | None) -> str:
    """Progress fingerprint: part count, content size, message id.

    A reasoning part streams content but does not advance the session's
    ``time.updated``, so content growth is the only honest progress signal.
    """
    parts = message_parts(message)
    size = sum(part_text_size(part) for part in parts)
    return f"{len(parts)}:{size}:{message.get('id', '') if isinstance(message, dict) else ''}"


#: Quick read-only commands a worker repeats as a matter of course: checking
#: where it is or what git says is not a loop, however often it happens.
LOOP_EXEMPT_COMMANDS = re.compile(
    r"^\s*(pwd|ls\b|git (status|log|diff|show|branch|rev-parse)\b|cat \S+$|echo\b)"
)
#: The same call with the same result this many times in one attempt is a loop.
LOOP_REPEATS = 3


def _tool_signature(part: dict[str, Any]) -> tuple[str, str] | None:
    """(call, result digest) of a completed tool part; None for parts that are not loops."""
    if part.get("type") != "tool":
        return None
    state = part.get("state") or {}
    if str(state.get("status") or "") not in ("completed", "error"):
        return None
    tool = str(part.get("tool") or part.get("name") or "")
    raw_input = state.get("input") or {}
    # OpenCode 1.x names the shell tool "bash"; 2.x names it "shell".
    if tool in ("bash", "shell"):
        command = str(raw_input.get("command") or "") if isinstance(raw_input, dict) else str(raw_input)
        command = " ".join(command.split())
        if not command or LOOP_EXEMPT_COMMANDS.match(command):
            return None
        call = f"shell: {command}"
    else:
        call = f"{tool}: {json.dumps(raw_input, sort_keys=True, default=str)}"
    output = str(state.get("output") or state.get("error") or "")
    if not output and isinstance(state.get("content"), list):
        # OpenCode 2.x keeps a tool's result as content parts.
        output = "".join(str(item.get("text") or "") for item in state["content"] if isinstance(item, dict))
    digest = hashlib.sha256(output[-4000:].encode("utf-8", "replace")).hexdigest()[:16]
    return call, digest


def _tool_started_ms(part: dict[str, Any]) -> float | None:
    """When a tool call started, in ms: ``state.time.start`` (1.x) or ``time.ran``/``created`` (2.x)."""
    started = ((part.get("state") or {}).get("time") or {}).get("start")
    if started is None:
        timings = part.get("time") or {}
        started = timings.get("ran") or timings.get("created")
    try:
        return float(started) if started is not None else None
    except (TypeError, ValueError):
        return None


def detect_tool_loop(messages: list[dict[str, Any]], *, since: float = 0.0) -> tuple[str, int] | None:
    """The call a worker keeps repeating with the same result, and how often.

    Only tool calls started at or after ``since`` (epoch seconds) count, so a
    loop already answered is not found again. Running the tests again after
    an edit is not a loop: the result differs. Running ``npm ci`` ten times
    into the same failure is (Dec 2026: 45 minutes of one job)."""
    counts: dict[tuple[str, str], int] = {}
    for message in messages:
        for part in message_parts(message):
            started = _tool_started_ms(part)
            if since and started and float(started) / 1000.0 < since:
                continue
            signature = _tool_signature(part)
            if signature is None:
                continue
            counts[signature] = counts.get(signature, 0) + 1
    worst = max(counts.items(), key=lambda item: item[1], default=None)
    if worst is None or worst[1] < LOOP_REPEATS:
        return None
    return worst[0][0], worst[1]


def running_shell_tool_secs(message: dict[str, Any] | None, now: float) -> int | None:
    """Seconds the newest running shell tool has been executing, if any.

    A running subagent (``task`` tool) is not a long tool and returns None so
    the stall decision applies.
    """
    parts = message_parts(message)
    for part in reversed(parts):
        if part.get("type") != "tool":
            continue
        name = str(part.get("tool") or part.get("name") or "").lower()
        state = part.get("state") or {}
        if name in SHELL_TOOL_NAMES and str(state.get("status") or "") == "running":
            timings = state.get("time") or {}
            start = timings.get("start") or (part.get("time") or {}).get("created") or 0
            if not start:
                return 0
            return max(0, int(now - float(start) / 1000.0))
        if name == "task":
            return None
    return None


def background_shell_secs(jobs: list[dict[str, Any]], now: float) -> int | None:
    """Seconds the oldest running background shell job has run, or None if none run.

    The oldest one, so the long-tool ceiling still catches a job that hangs
    while newer ones come and go.
    """
    ages = []
    for job in jobs:
        started = (job.get("time") or {}).get("started") or 0
        ages.append(max(0, int(now - float(started) / 1000.0)) if started else 0)
    return max(ages) if ages else None


def newest_running_task_age(message: dict[str, Any] | None, now: float) -> float | None:
    """Age of a running subagent tool call, used to diagnose a stall."""
    ages: list[float] = []
    for part in message_parts(message):
        if part.get("type") != "tool":
            continue
        name = str(part.get("tool") or part.get("name") or "").lower()
        state = part.get("state") or {}
        if name != "task" or str(state.get("status") or "") != "running":
            continue
        timings = state.get("time") or {}
        start = timings.get("start") or (part.get("time") or {}).get("created") or 0
        if start:
            ages.append(max(0.0, now - float(start) / 1000.0))
    return max(ages) if ages else None


def message_diagnosis(message: dict[str, Any] | None, now: float) -> dict[str, Any]:
    """Sanitized description of the newest message: evidence for a stall call."""
    parts = message_parts(message)
    part_types = [str(part.get("type") or "") for part in parts]
    sizes = [part_text_size(part) for part in parts]
    tool_secs = running_shell_tool_secs(message, now)
    return {
        "message_id": message.get("id") if isinstance(message, dict) else None,
        "part_types": part_types,
        "part_sizes": sizes,
        "fingerprint": message_fingerprint(message),
        "running_shell_tool_secs": tool_secs,
        "running_task_age": newest_running_task_age(message, now),
    }


def iter_session_ids(sessions: Iterable[dict[str, Any]]) -> list[str]:
    """Session IDs in list order. Never sorted, never truncated."""
    return [session_id(row) for row in sessions if session_id(row)]


def newest_session(sessions: Iterable[dict[str, Any]]) -> dict[str, Any] | None:
    """Newest session by canonical update time; ties keep list order."""
    best: dict[str, Any] | None = None
    best_updated = float("-inf")
    for row in sessions:
        updated = session_updated(row)
        if updated is None:
            continue
        if updated >= best_updated:
            best, best_updated = row, updated
    return best


def monotonic() -> float:
    """Test seam for the wall clock."""
    return time.time()
