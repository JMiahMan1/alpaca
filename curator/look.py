"""Vision model query tool for running jobs.

``python -m curator look IMAGE [IMAGE2] "question"`` prints a plain-text answer
from the local vision model. Usable from a job's shell inside its worktree.

Images must resolve (after symlinks) inside the job's worktree or the job
artifact directory. One question at a time across all jobs (file lock with
wait limit). 90 s total timeout, short max_tokens. Does NOT take the
local:single-gpu job slot and never loads, swaps or restarts a model: a chat
model that is in memory and can see is asked as background work, otherwise the
separate vision server. If the vision server is not healthy, prints "vision model not available" and exits 3.
"""

from __future__ import annotations

import base64
import contextlib
import fcntl
import json
import logging
import os
import re
import shutil
import sys
import time
from pathlib import Path

try:
    import urllib.error
    import urllib.request
except ImportError:
    urllib = None  # type: ignore[assignment]

log = logging.getLogger("curator.look")

LOOK_MAX_WAIT_S = 30.0
LOOK_TIMEOUT_S = 90.0
LOOK_HEALTH_TIMEOUT_S = 5.0
MAX_IMAGE_SIZE = 5 * 1024 * 1024  # 5 MB
MAX_IMAGE_DIMENSION = 1536  # max width/height in pixels
DEFAULT_QUESTION = "Describe the screen; list overlapping, cut-off, unreadable or off-screen elements, wrong alignment and very small controls, each with its position."
COMPARE_QUESTION = "Compare the two images. What visual differences do you see?"


def _get_vision_server_url() -> str:
    """Get the vision server URL from environment (read at call time for testability)."""
    return os.environ.get("VISION_LLAMA_SERVER_URL", "http://127.0.0.1:8084")


def _model_in_memory_that_sees() -> tuple[str, str] | None:
    """(proxy address, model) of a loaded chat model that can look at pictures, if there is one.

    The separate vision server works on the processor while a chat model holds the cards: minutes for one
    screen instead of seconds, and the jobs' own tests lose that processor time.
    """
    proxy = (os.environ.get("PROXY_URL") or "").rstrip("/")
    if not proxy or urllib is None:
        return None
    try:
        with urllib.request.urlopen(f"{proxy}/v1/vision/models", timeout=LOOK_HEALTH_TIMEOUT_S) as resp:
            listed = json.loads(resp.read()).get("data") or []
        return next(((proxy, str(m["id"])) for m in listed if m.get("loaded")), None)
    except Exception as exc:
        log.debug("no picture-reading model known from the proxy: %s", exc)
        return None


def household_chat_models() -> set[str] | None:
    """The local chat models background work may use without taking the household's voice assistant away.

    That is the household's own model (``PROXY_HOME_MODEL`` of the proxy). Where none is named it is
    whatever the cards hold right now. While the proxy is silent it is no model at all, because every
    local model is reached through it. None when no proxy is configured.
    """
    proxy = (os.environ.get("PROXY_URL") or "").rstrip("/")
    if not proxy or urllib is None:
        return None
    try:
        with urllib.request.urlopen(f"{proxy}/admin/runtime", timeout=LOOK_HEALTH_TIMEOUT_S) as resp:
            runtime = json.loads(resp.read())
        if runtime.get("home_model"):
            return {str(runtime["home_model"])}
        listed = runtime.get("loaded_models") or []
        return {str(m["name"]) for m in listed if isinstance(m, dict) and m.get("name") and m.get("engine") != "vision"}
    except Exception as exc:
        log.warning("the proxy does not say which local model may be used, so none is: %s", exc)
        return set()


def _get_lock_path() -> Path:
    """Get the absolute path for the look lock file, beside the Curator database."""
    # Use CURATOR_DB env var if set, otherwise default to data/curator/curator.db
    db_path = os.environ.get("CURATOR_DB") or "data/curator/curator.db"
    db_dir = Path(db_path).parent
    return db_dir / ".look.lock"


class LookError(Exception):
    """Raised when the look command fails with a specific exit code."""

    def __init__(self, message: str, exit_code: int):
        super().__init__(message)
        self.exit_code = exit_code


class VisionUnavailableError(LookError):
    """Vision server is not healthy; logged as unavailable, not failed."""


_lock_fd: int | None = None


def _acquire_lock() -> tuple[bool, float]:
    """Try to acquire the look lock using fcntl.flock. Returns (acquired, wait_time)."""
    global _lock_fd
    lock_path = _get_lock_path()
    lock_path.parent.mkdir(parents=True, exist_ok=True)

    start = time.time()
    while time.time() - start < LOOK_MAX_WAIT_S:
        try:
            # Open the lock file (create if needed)
            fd = os.open(lock_path, os.O_CREAT | os.O_WRONLY, 0o600)
            # Try to acquire exclusive non-blocking lock
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            # Lock acquired
            _lock_fd = fd
            return True, time.time() - start
        except (OSError, BlockingIOError):
            # Lock not available, close fd and wait
            with contextlib.suppress(Exception):
                os.close(fd)
            time.sleep(0.5)
    return False, time.time() - start


def _release_lock() -> None:
    """Release the look lock."""
    global _lock_fd
    if _lock_fd is not None:
        with contextlib.suppress(Exception):
            fcntl.flock(_lock_fd, fcntl.LOCK_UN)
            os.close(_lock_fd)
        _lock_fd = None


def _vision_health_check(timeout: float | None = None) -> bool:
    """Check if the vision llama server is healthy."""
    if timeout is None:
        timeout = LOOK_HEALTH_TIMEOUT_S
    if urllib is None:
        return False
    try:
        req = urllib.request.Request(
            _get_vision_server_url().rstrip("/") + "/health",
            headers={"User-Agent": "Alpaca-Curator/0.1"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status == 200
    except Exception:
        return False


def _encode_image(image_path: Path) -> tuple[str, str]:
    """Encode an image as base64 and return (base64_string, mime_type).

    Raises LookError with exit code 2 for unsupported formats, oversized images,
    or corrupted/unreadable images.
    """
    suffix = image_path.suffix.lower()
    if suffix == ".png":
        mime = "image/png"
    elif suffix in (".jpg", ".jpeg"):
        mime = "image/jpeg"
    elif suffix == ".webp":
        mime = "image/webp"
    else:
        raise LookError(f"Unsupported image format: {suffix}", 2)

    data = image_path.read_bytes()
    if len(data) > MAX_IMAGE_SIZE:
        raise LookError(f"Image too large: {len(data)} bytes (max {MAX_IMAGE_SIZE})", 2)

    # Try to scale down if Pillow is available
    try:
        import io

        from PIL import Image

        img = Image.open(io.BytesIO(data))
        # Force load to detect corruption early
        img.load()
        if img.width > MAX_IMAGE_DIMENSION or img.height > MAX_IMAGE_DIMENSION:
            img.thumbnail((MAX_IMAGE_DIMENSION, MAX_IMAGE_DIMENSION))
            buf = io.BytesIO()
            img.save(buf, format=img.format or "PNG")
            data = buf.getvalue()
    except ImportError:
        # Pillow not available, just check size
        pass
    except Exception as exc:
        # Corrupted or unreadable image
        raise LookError(f"Failed to decode image: {exc}", 2) from exc

    return base64.b64encode(data).decode("ascii"), mime


def _resolve_image_path(path_str: str, worktree: Path, artifact_dir: Path) -> Path:
    """Resolve an image path, ensuring it's inside worktree or artifact dir."""
    path = Path(path_str).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path

    # Resolve symlinks
    try:
        path = path.resolve(strict=True)
    except FileNotFoundError as exc:
        raise LookError(f"Image not found: {path_str}", 2) from exc

    # Check if path is inside worktree or artifact dir
    try:
        path.relative_to(worktree.resolve())
    except ValueError:
        try:
            path.relative_to(artifact_dir.resolve())
        except ValueError as exc:
            raise LookError(
                f"Image must be inside the job's worktree ({worktree}) or artifact directory ({artifact_dir})",
                2,
            ) from exc

    # Check file extension
    suffix = path.suffix.lower()
    if suffix not in (".png", ".jpg", ".jpeg", ".webp"):
        raise LookError(f"Unsupported image format: {suffix}. Supported: png, jpg, webp", 2)

    return path


def _query_vision_model(
    images: list[tuple[str, str]],
    question: str,
    timeout: float | None = None,
) -> str:
    """Send images and question to the vision model and return the answer."""
    if timeout is None:
        timeout = LOOK_TIMEOUT_S
    if urllib is None:
        raise LookError("urllib not available", 3)

    # Build the OpenAI-compatible chat completion request
    content: list[dict[str, object]] = [{"type": "text", "text": question}]
    for b64_data, mime in images:
        content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64_data}"}})

    in_memory = _model_in_memory_that_sees()
    server, model = in_memory or (_get_vision_server_url().rstrip("/"), "vision")
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 512,
        "temperature": 0.0,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }

    data = json.dumps(payload).encode("utf-8")
    url = server + "/v1/chat/completions"
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "User-Agent": "Alpaca-Curator/0.1",
            "X-Priority": "low",
        },
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", "replace")
            if resp.status != 200:
                raise LookError(f"Vision server returned {resp.status}: {body[:200]}", 3)
            result = json.loads(body)
            choices = result.get("choices", [])
            if not choices:
                raise LookError("Vision model returned no choices", 3)
            message = choices[0].get("message", {})
            content_text = message.get("content", "")
            if not content_text:
                raise LookError("Vision model returned empty content", 3)
            return content_text.strip()
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace") if exc.fp else ""
        raise LookError(f"Vision server HTTP error {exc.code}: {body[:200]}", 3) from exc
    except urllib.error.URLError as exc:
        raise LookError(f"Vision server connection error: {exc}", 3) from exc
    except json.JSONDecodeError as exc:
        raise LookError(f"Vision server returned invalid JSON: {exc}", 3) from exc
    except Exception as exc:
        raise LookError(f"Vision query failed: {exc}", 3) from exc


def _log_call(status: str, duration: float, image_count: int, worktree: str) -> None:
    """Log a look call."""
    log.info(
        "look call: status=%s duration=%.2fs images=%d worktree=%s",
        status,
        duration,
        image_count,
        worktree,
    )


#: What a screen must look like before its job is done. Measured layout tests
#: passed on a dialog that the page's own cards were covering (Dec 2026), so the
#: worker has to look at the pictures as well.
DESIGN_BAR = """
## Design bar: finished, polished, a pleasure to use
A screen that works but looks unfinished is not done. Before you report:
- Take screenshots at phone (390 px), tablet (820 px) and desktop (1440 px) of every screen, dialog and
  state you touched, open each picture and fix what looks wrong. Name the files in your report.
- One clear focus per screen. The main action stands out; the rest is quieter. No title said twice.
- Use the project's own components, colours, spacing steps, corner sizes and icons. Read a finished screen
  of the same app first and match it. No new visual style, no emoji as icons.
- Text lines up, spacing is even, nothing is cut off, overlaps, shines through or jumps when it loads.
- Dialogs and sheets lie above everything, are opaque enough to read, and scroll inside themselves.
- A choice looks like a choice: a visible edge, and clear selected, hover, focus, pressed and disabled looks.
- Loading, empty, error and saved states are designed, in plain words that say what to do next.
- Touch targets of 44 px, text contrast of 4.5:1, full keyboard use with a visible focus, a name for every
  control, and no motion for people who asked for less.
- Show people names and words they know, never ids, code words or raw errors.
"""


# Regex for UI job detection: only frontend_ui kind, "screenshot", "layout", and *.tsx mentions
_UI_WORD_RE = re.compile(r"\b(?:screenshot|layout|\.tsx)\b", re.IGNORECASE)


def look_command() -> str:
    """The command as a job can run it here: the short name only when installed."""
    return "curator-look" if shutil.which("curator-look") else f"bash {Path(__file__).with_name('curator-look.sh')}"


def add_ui_job_instructions(kind: str, brief_text: str | None = None) -> str | None:
    """Return the vision helper and design bar to add to UI job briefs, or None if not a UI job.

    Only for UI jobs (kind frontend_ui, or the brief mentions screenshot, layout or *.tsx).
    """
    is_ui = kind == "frontend_ui"
    if not is_ui and brief_text:
        lowered = brief_text.lower()
        is_ui = _UI_WORD_RE.search(lowered) is not None

    if not is_ui:
        return None

    lines = [
        "",
        "## Vision helper",
        f'You can ask the local vision model about a screenshot: `{look_command()} IMAGE.png "your question"` (or two images to compare). The answer is a hint to verify with DOM measurements, not proof. A headless Chromium is available through PLAYWRIGHT_BROWSERS_PATH.',
        DESIGN_BAR,
    ]
    return "\n".join(lines)


def run_look(
    image_paths: list[str],
    question: str | None,
    worktree: str | None = None,
) -> int:
    """Main entry point for the look command.

    Args:
        image_paths: List of 1 or 2 image file paths
        question: Question to ask (None for default)
        worktree: Optional explicit worktree path

    Returns:
        Exit code (0 = success, 2 = usage/path error, 3 = vision unavailable)
    """
    if not image_paths:
        raise LookError("Usage: python -m curator look IMAGE [IMAGE2] \"question\"", 2)
    if len(image_paths) > 2:
        raise LookError("At most two images allowed", 2)

    # Determine worktree and artifact directory
    if worktree:
        wt = Path(worktree).resolve()
    else:
        # Try to find from environment or current directory
        wt = Path(wt_env).resolve() if (wt_env := os.environ.get("CURATOR_WORKTREE")) else Path.cwd().resolve()

    # Artifact directory for a worktree job is <worktree>/.curator-reports; it
    # lives inside the worktree, so the worktree check alone is sufficient.
    artifact_dir = wt / ".curator-reports"

    # Resolve image paths
    resolved_paths = []
    for img_path in image_paths:
        resolved = _resolve_image_path(img_path, wt, artifact_dir)
        resolved_paths.append(resolved)

    # Encode images
    images = []
    for path in resolved_paths:
        images.append(_encode_image(path))

    # Default question
    if question is None:
        question = DEFAULT_QUESTION if len(images) == 1 else COMPARE_QUESTION

    # Acquire lock
    acquired, wait_time = _acquire_lock()
    if not acquired:
        _log_call("busy", wait_time, len(images), str(wt))
        raise LookError("Another vision query is in progress (lock timeout)", 3)

    start_time = time.time()
    try:
        # Health check
        if not _model_in_memory_that_sees() and not _vision_health_check():
            _log_call("unavailable", time.time() - start_time, len(images), str(wt))
            raise VisionUnavailableError("vision model not available", 3)

        # Query vision model
        answer = _query_vision_model(images, question)
        duration = time.time() - start_time
        _log_call("ok", duration, len(images), str(wt))
        print(answer)
        return 0
    except VisionUnavailableError:
        raise
    except LookError:
        duration = time.time() - start_time
        _log_call("failed", duration, len(images), str(wt))
        raise
    except Exception as exc:
        duration = time.time() - start_time
        _log_call("failed", duration, len(images), str(wt))
        raise LookError(f"Unexpected error: {exc}", 3) from exc
    finally:
        _release_lock()


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="curator look",
        description="Ask the local vision model about an image (or compare two).",
        add_help=False,
    )
    parser.add_argument("args", nargs="*", help=argparse.SUPPRESS)
    parser.add_argument("--worktree", default=None, help="Explicit worktree path")
    parser.add_argument("--json", action="store_true", help="Output JSON instead of plain text")
    parser.add_argument("-h", "--help", action="help", help="Show this help message and exit")

    args = parser.parse_args(argv)

    # Parse positional args: IMAGE [IMAGE2] [question]
    positional = args.args
    if not positional:
        parser.error("Usage: python -m curator look IMAGE [IMAGE2] \"question\"")
    if len(positional) > 3:
        parser.error("At most two images and one question allowed")

    # Determine images and question
    # If 1 arg: 1 image, default question
    # If 2 args: could be 2 images (default compare question) or 1 image + question
    # If 3 args: 2 images + question
    # Heuristic: if the last arg looks like a question (contains space or ? or is long), treat it as question
    images = []
    question = None

    if len(positional) == 1:
        images = [positional[0]]
    elif len(positional) == 2:
        # Check if second arg exists as a file (image) or is a question
        second = positional[1]
        second_path = Path(second)
        if second_path.exists() and second_path.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
            images = [positional[0], positional[1]]
        else:
            images = [positional[0]]
            question = positional[1]
    else:  # len == 3
        images = [positional[0], positional[1]]
        question = positional[2]

    # Validate image count
    if len(images) > 2:
        parser.error("At most two images allowed")
    if not images:
        parser.error("At least one image required")

    try:
        return run_look(images, question, args.worktree)
    except LookError as exc:
        if not args.json:
            print(exc, file=sys.stderr)
        else:
            print(json.dumps({"error": str(exc), "exit_code": exc.exit_code}), file=sys.stderr)
        return exc.exit_code


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
