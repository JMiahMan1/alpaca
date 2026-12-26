"""Alpaca's studios for running jobs: pictures, speech, music, podcasts, animations and reading pictures.

``curator-studio <what> ...`` calls the same web routes as the dashboard and writes the result as a file in
the job's folder. Everything is asked for as background work, so a person or the voice assistant always goes
first; a picture can therefore take a few minutes.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from .look import _resolve_image_path

TIMEOUT_S = 1800.0
#: Between two looks at an order that takes minutes.
ASK_AGAIN_S = 5.0
SPEAKER_LINE = re.compile(r"\s*\[?\s*(host[ _]?[ab]|guest)\b", re.IGNORECASE)


class StudioError(Exception):
    pass


def _url() -> str:
    return (os.environ.get("ALPACA_WEB_URL") or "http://alpaca-web:5000").rstrip("/")


def _call(path: str, data: bytes | None = None, content_type: str = "application/json") -> dict[str, Any]:
    headers = {"Content-Type": content_type, "X-Priority": "low", "User-Agent": "Alpaca-Curator/0.1"}
    request = urllib.request.Request(_url() + path, data=data, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as exc:
        text = exc.read().decode("utf-8", "replace")
        raise StudioError(f"the studio answered {exc.code}: {text[:500]}") from exc
    except (OSError, ValueError) as exc:
        raise StudioError(f"the studio could not be reached: {exc}") from exc


def _post(path: str, body: dict[str, Any]) -> dict[str, Any]:
    return _call(path, json.dumps(body).encode())


def _upload(path: str, fields: dict[str, str], files: list[tuple[str, Path]]) -> dict[str, Any]:
    edge = uuid.uuid4().hex
    parts = [f'--{edge}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
             for k, v in fields.items()]
    for name, file in files:
        head = f'--{edge}\r\nContent-Disposition: form-data; name="{name}"; filename="{file.name}"\r\n\r\n'
        parts += [head.encode(), file.read_bytes(), b"\r\n"]
    return _call(path, b"".join([*parts, f"--{edge}--\r\n".encode()]), f"multipart/form-data; boundary={edge}")


def _folder() -> Path:
    return Path(os.environ.get("CURATOR_WORKTREE") or Path.cwd()).resolve()


def _source(name: str) -> Path:
    if name.lower().endswith(".pdf"):
        path = Path(name).resolve()
        if not path.is_file() or not path.is_relative_to(_folder()):
            raise StudioError(f"{name} is not a file in this job's folder")
        return path
    return _resolve_image_path(name, _folder(), _folder() / ".curator-reports")


def _target(name: str, endings: tuple[str, ...]) -> Path:
    path = Path(name).resolve()
    if not path.is_relative_to(_folder()):
        raise StudioError(f"{name} is outside this job's folder")
    if path.suffix.lower() not in endings:
        raise StudioError(f"{name} must end in {' or '.join(endings)}")
    return path


def _save(path: Path, coded: str | None) -> str:
    if not coded:
        raise StudioError("the studio sent no result")
    data = base64.b64decode(coded.rpartition(",")[2])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return f"wrote {path} ({len(data) // 1024 or 1} KB)"


def _model(kind: str, name: str | None) -> str:
    """The model asked for, or the first one the page itself would offer."""
    if name:
        return name
    route = {"make": "/api/sd/models", "edit": "/api/sd/models", "see": "/api/models/vision"}[kind]
    offered = [m if isinstance(m, str) else str(m.get("name") or m.get("id") or "")
               for m in _call(route).get("models", [])]
    if kind != "see":
        # Few-step models come first: the same quality for most uses in a fraction of the time.
        wanted = [m for m in offered if ("edit" in m.lower()) or kind == "make"]
        offered = sorted(wanted, key=lambda m: not any(w in m.lower() for w in ("rapid", "turbo", "lightning")))
    if not offered:
        raise StudioError("no suitable model is installed")
    return offered[0]


def _text(value: str) -> str:
    """The words themselves, or the contents of a file named with a leading @."""
    if not value.startswith("@"):
        return value
    path = Path(value[1:]).resolve()
    if not path.is_relative_to(_folder()) or not path.is_file():
        raise StudioError(f"{value[1:]} is not a file in this job's folder")
    return path.read_text(encoding="utf-8")


def picture(a: argparse.Namespace) -> str:
    out = _target(a.out, (".png",))
    answer = _post("/api/sd/generate", {"model": _model("make", a.model), "prompt": _text(a.prompt), "size": a.size, "n": 1})
    return _save(out, (answer.get("data") or [{}])[0].get("b64_json"))


def edit(a: argparse.Namespace) -> str:
    out = _target(a.out, (".png",))
    images = [("image", _source(name)) for name in [a.image, *a.extra]]
    answer = _upload("/api/sd/edit", {"model": _model("edit", a.model), "prompt": _text(a.prompt), "size": "auto"}, images)
    return _save(out, (answer.get("data") or [{}])[0].get("b64_json"))


def speak(a: argparse.Namespace) -> str:
    out = _target(a.out, (".wav",))
    answer = _post("/api/audio/tts", {"text": _text(a.text), "voice": a.voice, "speed": a.speed})
    return _save(out, answer.get("audio_b64"))


def music(a: argparse.Namespace) -> str:
    out = _target(a.out, (".wav",))
    answer = _post("/api/audio/music", {"prompt": _text(a.prompt), "duration_s": a.seconds})
    return _save(out, answer.get("audio_b64"))


def _ordered(request: dict[str, Any]) -> dict[str, Any]:
    """A long piece of sound: ordered, then asked for until it is there."""
    job = _post("/api/audio/music/jobs", request).get("job") or {}
    while job.get("status") not in ("done", "error"):
        time.sleep(ASK_AGAIN_S)
        job = _call(f"/api/audio/music/jobs/{job['id']}").get("job") or {}
    if job["status"] == "error":
        raise StudioError(f"it could not be made: {job.get('error')}")
    return job


def song(a: argparse.Namespace) -> str:
    out = _target(a.out, (".wav",))
    return _save(out, _ordered({"prompt": _text(a.prompt), "lyrics": _text(a.lyrics), "duration_s": a.seconds}).get("audio_b64"))


def sheets(a: argparse.Namespace) -> str:
    folder = _target(f"{a.folder}/song.mid", (".mid",)).parent
    source = Path(a.song).resolve()
    if not source.is_file() or not source.is_relative_to(_folder()):
        raise StudioError(f"{a.song} is not a file in this job's folder")
    job = _ordered({"change": "sheets", "source_b64": base64.b64encode(source.read_bytes()).decode(),
                    "lyrics": _text(a.lyrics), "title": source.stem.replace("-", " ").title()})
    report = (job.get("meta") or {}).get("report") or {}
    heard = {name: report.get(name) for name in ("key", "bpm", "chords", "beats_with_the_written_chord_percent", "tune_on_pitch_percent", "warnings")}
    return "\n".join([*(_save(folder / name, coded) for name, coded in (job.get("files") or {}).items()), json.dumps(heard)])


def talk(a: argparse.Namespace) -> str:
    out = _target(a.out, (".wav",))
    voices = dict(voice.split("=", 1) for voice in a.voice if "=" in voice)
    lines = []
    for number, line in enumerate(filter(str.strip, _text(a.script).splitlines()), 1):
        name, _, words = line.partition(":")
        if name.strip() not in voices or not words.strip():
            raise StudioError(f"line {number} must be 'Name: words' with a name given as --voice Name='how it sounds'")
        lines.append({"speaker": name.strip(), "text": words.strip()})
    order = {"speakers": {name: {"how": how} for name, how in voices.items()}, "lines": lines}
    return _save(out, _ordered({"talk": order}).get("audio_b64"))


def podcast(a: argparse.Namespace) -> str:
    out = _target(a.out, (".wav",))
    script = _text(a.script)
    if not any(SPEAKER_LINE.match(line) for line in script.splitlines()):
        script = _post("/api/podcast/draft", {"topic": script[:2000], "target_words": a.words}).get("script") or ""
        out.parent.mkdir(parents=True, exist_ok=True)
        out.with_suffix(".txt").write_text(script, encoding="utf-8")
    answer = _post("/api/podcast/render", {"script": script, "bed_preset": a.bed, "return_data_uri": True})
    return _save(out, answer.get("audio_b64") or answer.get("data_uri"))


def animate(a: argparse.Namespace) -> str:
    out = _target(a.out, (".webp", ".gif"))
    images = [("images", _source(name)) for name in a.images]
    kind = a.kind or ("crossfade" if len(images) > 1 else "ken_burns")
    return _save(out, _upload("/api/image/animate", {"kind": kind, "format": out.suffix[1:].lower()}, images).get("data_uri"))


def read(a: argparse.Namespace) -> str:
    source = _source(a.file)
    answer = _upload("/api/vision/ocr", {"model": _model("see", a.model)}, [("file", source)])
    text = (answer.get("ocr_result") or {}).get("full_text") or ""
    return f"{text}\n\n{answer['warning']}" if answer.get("warning") else text


def describe(a: argparse.Namespace) -> str:
    source = _source(a.image)
    answer = _upload("/api/vision/describe", {"model": _model("see", a.model)}, [("image", source)])
    return str(answer.get("image_description") or "")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="curator-studio", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="what", required=True)

    def add(run: Any, help_text: str, *positional: str) -> argparse.ArgumentParser:
        command = sub.add_parser(run.__name__, help=help_text)
        for name in positional:
            command.add_argument(name)
        command.set_defaults(run=run)
        return command

    p = add(picture, "draw a new picture", "prompt", "out")
    p.add_argument("--size", default="1024x1024")
    p.add_argument("--model")
    p = add(edit, "change a picture as told, keeping the rest", "image", "prompt", "out")
    p.add_argument("--with", dest="extra", action="append", default=[], help="a second picture the prompt refers to")
    p.add_argument("--model")
    p = add(speak, "speak a text (or @file)", "text", "out")
    p.add_argument("--voice", default="af_heart")
    p.add_argument("--speed", type=float, default=1.0)
    p = add(music, "compose music", "prompt", "out")
    p.add_argument("--seconds", type=int, default=20)
    p = add(song, "a song with singing, up to 4 minutes", "prompt", "out")
    p.add_argument("--lyrics", default="", help="the words (or @file) with [Verse] and [Chorus] lines; 'auto' writes them, empty is instrumental")
    p.add_argument("--seconds", type=int, default=120)
    p = add(sheets, "chords, tune and words of a song as sheet music", "song", "folder")
    p.add_argument("--lyrics", default="", help="the words as they are sung (or @file)")
    p = add(talk, "people talking in lifelike voices: @script with 'Name: words' lines", "script", "out")
    p.add_argument("--voice", action="append", default=[], required=True, help="Name='how this person sounds', once for each person")
    p = add(podcast, "two hosts: a topic, or @script with 'HOST A:' / 'HOST B:' lines", "script", "out")
    p.add_argument("--words", type=int, default=400)
    p.add_argument("--bed", default="lofi_calm")
    p = sub.add_parser("animate", help="bring one or more pictures into motion")
    p.add_argument("images", nargs="+")
    p.add_argument("out")
    p.add_argument("--kind", choices=("ken_burns", "parallax", "crossfade"))
    p.set_defaults(run=animate)
    p = add(read, "print the text in a picture or PDF", "file")
    p.add_argument("--model")
    p = add(describe, "print a description of a picture", "image")
    p.add_argument("--model")
    return parser


_WANTS_STUDIO = re.compile(
    r"\b(?:image|picture|photo|illustration|artwork|poster|flyer|banner|icon|sprite|animation|audio|sound|speech|"
    r"narrat\w*|voice-?over|music|song|podcast|ocr)s?\b", re.IGNORECASE)


def studio_command() -> str:
    return f"bash {Path(__file__).with_name('curator-studio.sh')}"


def add_studio_instructions(brief_text: str | None) -> str:
    """A short note on the studios for a job that could use them, else nothing."""
    if not brief_text or not _WANTS_STUDIO.search(brief_text):
        return ""
    return (
        "\n\n## Studio\n"
        "If the task needs new media, make it with the local studios instead of a placeholder: "
        f"`{studio_command()} picture|edit|speak|talk|music|song|sheets|podcast|animate|read|describe ...` "
        "(`--help` after each shows its options). Files go into your folder. A picture can take a few minutes. "
        "Check a picture with `describe` before you use it. Never make pictures of real people.\n"
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        print(args.run(args))
        return 0
    except Exception as exc:  # the worker needs the reason in one line, not a traceback
        print(f"curator-studio: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
