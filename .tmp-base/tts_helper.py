"""Kokoro on a further graphics card, in a process of its own.

Long texts are spoken on every card with room. A CUDA process keeps several hundred megabytes on every card
it ever touched until it ends, whatever it unloads. The household's language model fills that card to the last
megabyte: after one podcast it could not load again and the voice assistants were silent (Dec 2026). So the
speech server itself stays on its own card, and the helper gives everything back by ending: when it had
nothing to say for ``IDLE_S``, or when the server is gone.

Run as ``python3 tts_helper.py <card> <model>``: pickled requests on stdin, answers on stdout.
"""

from __future__ import annotations

import ctypes
import os
import pickle
import select
import subprocess
import sys
import threading
import time
from typing import Any

#: A podcast asks line after line; between two of them the helper stays.
IDLE_S = float(os.getenv("AUDIO_TTS_HELPER_IDLE_S", "10"))
START_S = 90.0
SAY_S = 120.0


#: Both processes and the driver's own list must mean the same card by the same number.
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")


def _readable(source, seconds: float) -> bool:
    """Whether there is something to read within ``seconds`` (``select`` refuses past 1024 open files)."""
    poll = select.poll()
    poll.register(source, select.POLLIN | select.POLLHUP)
    return bool(poll.poll(seconds * 1000))


class _Memory(ctypes.Structure):
    _fields_ = [(name, ctypes.c_ulonglong) for name in ("total", "free", "used")]


def free_mb(card: int) -> int:
    """Free megabytes on a card, from the driver.

    Asking through torch would open the card in the asking process and keep memory there for good.
    Raises OSError when the driver does not say.
    """
    nvml = ctypes.CDLL("libnvidia-ml.so.1")
    handle, memory = ctypes.c_void_p(), _Memory()
    if (
        nvml.nvmlInit_v2()
        or nvml.nvmlDeviceGetHandleByIndex_v2(card, ctypes.byref(handle))
        or nvml.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(memory))
    ):
        raise OSError(f"the driver says nothing about card {card}")
    return memory.free >> 20


class HelperGone(RuntimeError):
    """The helper ended or its card is full. The caller speaks the sentence itself."""


class Helper:
    """The server's side. Starts at once and is ready some seconds later; nobody has to wait for that."""

    def __init__(self, card: int, model: str, command: list[str] | None = None):
        self.card = card
        self._process = subprocess.Popen(
            command or [sys.executable, os.path.abspath(__file__), str(card), model],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        )
        self._turn = threading.Lock()
        self._ready = False

    def alive(self) -> bool:
        return self._process.poll() is None

    def wait_ready(self, wanted) -> bool:
        """True once it can speak; False when it ended or ``wanted()`` says that nothing is left to say."""
        until = time.monotonic() + START_S
        while not self._ready:
            if not self.alive() or not wanted() or time.monotonic() > until:
                return False
            if _readable(self._process.stdout, 0.1):
                try:
                    self._ready = self._read(1.0) == "ready"
                except HelperGone:
                    return False
        return True

    def say(self, text: str, options: dict[str, Any]) -> list:
        with self._turn:
            try:
                pickle.dump((text, options), self._process.stdin)
                self._process.stdin.flush()
            except OSError as exc:
                raise HelperGone("it ended") from exc
            answer = self._read(SAY_S)
        if isinstance(answer, str):
            raise HelperGone(answer)
        return answer

    def _read(self, seconds: float) -> Any:
        if not _readable(self._process.stdout, seconds):
            self.stop()
            raise HelperGone("no answer")
        try:
            return pickle.load(self._process.stdout)
        except (EOFError, pickle.UnpicklingError) as exc:
            raise HelperGone("it ended") from exc

    def stop(self) -> None:
        self._process.kill()
        self._process.wait()


def _serve(card: int, model: str) -> None:
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)  # what the libraries print must not land between the answers
    import numpy as np
    from kokoro import KModel, KPipeline

    pipe = KPipeline(lang_code="a", repo_id=model, model=KModel(repo_id=model).to(f"cuda:{card}").eval())

    def answer(what: Any) -> None:
        pickle.dump(what, out)
        out.flush()

    answer("ready")
    while _readable(0, IDLE_S):
        try:
            text, options = pickle.load(sys.stdin.buffer.raw)
        except EOFError:
            return
        try:
            sound = [np.asarray(r.audio, dtype=np.float32) for r in pipe(text, **options) if r.audio is not None]
        except Exception as exc:
            answer(f"{type(exc).__name__}: {exc}")
            return
        answer(sound)


if __name__ == "__main__":
    _serve(int(sys.argv[1]), sys.argv[2])
