"""Play one model-made pygame headless in a sealed container.

Starts the game with a fixed random seed, injects keyboard and mouse events,
captures periodic screenshots, enforces a wall-clock deadline under 60 s, and
prints a single JSON summary line with ``frames``, ``moving``, ``ended``, and
``error`` (plus ``timed_out`` when the wall-clock deadline fires).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import runpy
import signal
import time
import traceback
from typing import Any

DEFAULT_END_FRAMES = 960
DEFAULT_SHOTS = (30, 240, 500, 900)
DEFAULT_MAX_WALL_S = 55.0
SAMPLE_EVERY = 30
MAX_ERROR_CHARS = 1000
MAX_TRACEBACK_LINES = 15


def _format_traceback_tail(exc: BaseException) -> str:
    """Return a concise traceback tail suitable for JSON reporting."""
    tb = traceback.format_exc().strip()
    if tb and tb != "NoneType: None":
        lines = tb.splitlines()[-MAX_TRACEBACK_LINES:]
        tail = "\n".join(lines).strip()
        if tail:
            return tail[-MAX_ERROR_CHARS:]
    only = "".join(traceback.format_exception_only(type(exc), exc)).strip()
    return only[-MAX_ERROR_CHARS:]


def _uses_opengl(src: str) -> bool:
    if not src or not os.path.exists(src):
        return False
    with open(src, encoding="utf-8", errors="ignore") as f:
        return "OPENGL" in f.read()


def _emit_json(info: dict[str, Any]) -> None:
    print(json.dumps(info), flush=True)


def run(
    src: str,
    out: str,
    *,
    end_frames: int = DEFAULT_END_FRAMES,
    shots: tuple[int, ...] = DEFAULT_SHOTS,
    max_wall_s: float = DEFAULT_MAX_WALL_S,
) -> dict[str, Any]:
    """Configure SDL, monkeypatch pygame hooks, run ``src``, and return info."""
    gl = _uses_opengl(src)
    os.environ["SDL_AUDIODRIVER"] = "dummy"
    if not gl:
        os.environ["SDL_VIDEODRIVER"] = "dummy"

    # Import pygame AFTER SDL_VIDEODRIVER / SDL_AUDIODRIVER are set so SDL
    # picks up the dummy driver for non-OpenGL games and virtual screen for GL.
    import pygame

    random.seed(4)
    shot_set = set(shots)
    n = 0  # Frame count, incremented once per rendered frame
    frame_state: dict[str, Any] = {"counted": False, "id": -1, "clock_used": False}  # Single frame token per cycle
    held: dict[int, int] = {}
    info: dict[str, Any] = {
        "frames": 0,
        "moving": 0,
        "ended": False,
        "error": "",
    }
    last: bytes | None = None
    start_time = time.monotonic()

    def _finish_now(exit_code: int = 0) -> None:
        _emit_json(info)
        os._exit(exit_code)

    def _on_deadline(_signum: int, _frame: Any) -> None:
        info["timed_out"] = True
        if not info["error"]:
            info["error"] = f"wall clock deadline exceeded ({max_wall_s:g}s)"
        _finish_now(0)

    has_alarm = hasattr(signal, "SIGALRM") and hasattr(signal, "setitimer")
    if has_alarm and max_wall_s > 0:
        signal.signal(signal.SIGALRM, _on_deadline)
        signal.setitimer(signal.ITIMER_REAL, max_wall_s)

    keys = [
        pygame.K_LEFT,
        pygame.K_RIGHT,
        pygame.K_UP,
        pygame.K_DOWN,
        pygame.K_SPACE,
        pygame.K_a,
        pygame.K_d,
        pygame.K_w,
    ]
    real_flip = pygame.display.flip
    real_update = pygame.display.update

    class _Pressed:
        def __getitem__(self, k: int) -> bool:
            return k in held

        def __len__(self) -> int:
            return 512

    class _FakeClock:
        def tick(self, framerate: float = 60) -> int:
            # Count frame in Clock.tick() when the game has a clock.
            # If no frame was counted since the last tick, bump the token and step().
            # Then reset the cycle flag so flip/update within the ticked frame do not also count.
            if not frame_state["counted"]:
                frame_state["id"] += 1
                step(frame_state["id"])
            frame_state["clock_used"] = True
            frame_state["counted"] = False
            return int(1000 / (framerate or 60))

        def tick_busy_loop(self, framerate: float = 60) -> int:
            if not frame_state["counted"]:
                frame_state["id"] += 1
                step(frame_state["id"])
            frame_state["clock_used"] = True
            frame_state["counted"] = False
            return int(1000 / (framerate or 60))

        def get_fps(self) -> float:
            return 60.0

        def get_time(self) -> int:
            return 16

        def get_rawtime(self) -> int:
            return 5

    pygame.key.get_pressed = lambda: _Pressed()
    pygame.time.Clock = _FakeClock
    pygame.time.get_ticks = lambda: int(n * 1000 / 60) + 1000
    pygame.time.wait = lambda ms: ms
    pygame.time.delay = lambda ms: ms

    def tap(k: int) -> None:
        held[k] = n + random.randint(6, 40)
        pygame.event.post(
            pygame.event.Event(
                pygame.KEYDOWN,
                key=k,
                mod=0,
                unicode=" " if k == pygame.K_SPACE else "",
                scancode=0,
            )
        )

    def picture() -> Any:
        s = pygame.display.get_surface()
        if not (s and s.get_flags() & pygame.OPENGL):
            return s
        from OpenGL.GL import (
            GL_PACK_ALIGNMENT,
            GL_RGB,
            GL_UNSIGNED_BYTE,
            glPixelStorei,
            glReadPixels,
        )

        glPixelStorei(GL_PACK_ALIGNMENT, 1)
        w, h = s.get_size()
        d = glReadPixels(0, 0, w, h, GL_RGB, GL_UNSIGNED_BYTE)
        return pygame.transform.flip(
            pygame.image.frombytes(bytes(d), (w, h), "RGB"),
            False,
            True,
        )

    def _thumbnail_bytes(surf: Any) -> bytes:
        converted = pygame.Surface.convert(surf, 24)
        try:
            small = pygame.transform.smoothscale(converted, (64, 48))
        except Exception:
            small = pygame.transform.scale(converted, (64, 48))
        return pygame.image.tobytes(small, "RGB")

    def step(fid: int = -1) -> None:
        nonlocal n, last, frame_state, held
        # One frame counted per distinct flip/update cycle.
        # flip/update wrappers pass the current frame id; step() no-ops if that
        # id was already counted this cycle. Event wrappers pass -1 and never
        # increment n.
        if fid >= 0:
            if frame_state["counted"]:
                return
            frame_state["counted"] = True
        # Timeout check applies to every step() call.
        if max_wall_s > 0 and (time.monotonic() - start_time) >= max_wall_s:
            info["timed_out"] = True
            info["error"] = f"wall clock deadline exceeded ({max_wall_s:g}s)"
            _finish_now(0)
        if fid < 0:
            # Event wrapper - don't count as a frame, just check timeout above
            return
        n += 1
        frame_state["id"] = fid
        info["frames"] = n
        need_pic = (n % SAMPLE_EVERY == 0) or (n in shot_set)
        s = picture() if need_pic else pygame.display.get_surface()
        if s and n % SAMPLE_EVERY == 0:
            b = _thumbnail_bytes(s)
            if last is None:
                last = b
            else:
                info["moving"] += int(b != last)
                last = b
        if n in shot_set and s:
            parent = os.path.dirname(out)
            if parent:
                os.makedirs(parent, exist_ok=True)
            pygame.image.save(s, f"{out}-{n}.png")
        for k in [key for key, release_at in held.items() if release_at < n]:
            del held[k]
            pygame.event.post(
                pygame.event.Event(pygame.KEYUP, key=k, mod=0, scancode=0)
            )
        if n == 40:
            for k in (pygame.K_RETURN, pygame.K_SPACE):
                tap(k)
            if s:
                center = s.get_rect().center
                pygame.event.post(
                    pygame.event.Event(
                        pygame.MOUSEBUTTONDOWN,
                        button=1,
                        pos=center,
                    )
                )
                pygame.event.post(
                    pygame.event.Event(
                        pygame.MOUSEBUTTONUP,
                        button=1,
                        pos=center,
                    )
                )
        if n > 50 and n % 14 == 0:
            tap(random.choice(keys))
        if n >= end_frames:
            info["ended"] = False
            _finish_now(0)

    def _flip() -> None:
        real_flip()
        # Count in flip only if clock is not being used as the frame counter.
        if not frame_state["clock_used"] and not frame_state["counted"]:
            frame_state["id"] += 1
            step(frame_state["id"])

    def _update(*args: Any, **kwargs: Any) -> None:
        real_update(*args, **kwargs)
        # Count in update only if clock is not being used as the frame counter.
        if not frame_state["clock_used"] and not frame_state["counted"]:
            frame_state["id"] += 1
            step(frame_state["id"])

    pygame.display.flip = _flip
    pygame.display.update = _update

    def _polled(real: Any) -> Any:
        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            # Event wrappers reset the cycle flag and never increment n
            frame_state["counted"] = False
            step(-1)
            return real(*args, **kwargs)

        return _wrapped

    pygame.event.get = _polled(pygame.event.get)
    pygame.event.poll = _polled(pygame.event.poll)
    pygame.event.pump = _polled(pygame.event.pump)
    real_wait = pygame.event.wait

    def _wait(*args: Any, **kwargs: Any) -> Any:
        while not pygame.event.peek():
            frame_state["counted"] = False
            step(-1)  # Don't count as frames
        return real_wait(*args, **kwargs)

    pygame.event.wait = _wait

    try:
        if src:
            runpy.run_path(src, run_name="__main__")
            info["ended"] = True
    except SystemExit as exc:
        info["ended"] = True
        if exc.code not in (0, None):
            info["error"] = f"SystemExit: {exc.code}"
    except BaseException as exc:
        info["error"] = _format_traceback_tail(exc)
    finally:
        if has_alarm:
            signal.setitimer(signal.ITIMER_REAL, 0)

    return info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Play a pygame script headless and print a JSON report."
    )
    parser.add_argument("src", help="Path to the Python pygame script.")
    parser.add_argument("out", help="Output path prefix for screenshots.")
    parser.add_argument(
        "--max-frames",
        type=int,
        default=DEFAULT_END_FRAMES,
        help="Stop after this many frames (default: %(default)s).",
    )
    parser.add_argument(
        "--max-wall-s",
        type=float,
        default=DEFAULT_MAX_WALL_S,
        help="Wall-clock deadline in seconds (default: %(default)s).",
    )
    args = parser.parse_args(argv)
    info = run(
        args.src,
        args.out,
        end_frames=args.max_frames,
        max_wall_s=args.max_wall_s,
    )
    _emit_json(info)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
