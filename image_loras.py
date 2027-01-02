"""Add-ons (LoRAs) for the picture models: small files that teach a model one more thing.

They lie in one folder as ``<name>.safetensors``. Next to one may lie ``<name>.json`` with what
people and programs need to know about it: ``label``, ``about``, ``models`` (parts of the names
of the models it was made for), ``strength``, ``words`` (what the prompt must begin with),
``with`` (names of others that come along, such as one that needs fewer steps),
``image_defaults`` (steps and guidance it needs), ``change`` (the photo change it was made for,
such as ``edit.face``: that change then uses it by itself), ``video`` (whether it may be used
on /v1/videos/generations), and ``beloved_only`` (whether it requires X-Beloved-Request: 1).
"""

import json
import re
from pathlib import Path
from typing import Any

#: Where the picture engine's container sees the folder.
ENGINE_FOLDER = "/router-models/companions/lora"
#: Two or three at once work; more spoil the picture and fill the cards.
MOST_AT_ONCE = 4
STRONGEST = 2.0
#: A LoRA is a small file; anything larger is a whole model.
LARGEST = 4 * 10**9
#: So much of the disk stays free, in bytes.
KEEP_FREE = 5 * 10**9
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,118}")
_LINK = re.compile(
    r"https://huggingface\.co/([\w.-]+/[\w.-]+)/(?:resolve|blob)/([\w.-]+)/([\w./ %-]+\.safetensors)(?:\?download=true)?"
)


def _notes(file: Path) -> dict[str, Any]:
    try:
        notes = json.loads(file.with_suffix(".json").read_text())
    except (OSError, ValueError):
        return {}
    return notes if isinstance(notes, dict) else {}


def installed(folder: Path) -> list[dict[str, Any]]:
    """Every add-on in the folder, by name."""
    found = []
    for file in sorted(folder.glob("*.safetensors")) if folder.is_dir() else []:
        if not is_valid_lora_file(file):
            continue
        notes = _notes(file)
        found.append(
            {
                "name": file.stem,
                "label": str(notes.get("label") or file.stem.replace("_", " ")),
                "about": str(notes.get("about") or ""),
                "models": [str(part) for part in notes.get("models") or []],
                "strength": float(notes.get("strength") or 1.0),
                "words": str(notes.get("words") or ""),
                "with": [str(name) for name in notes.get("with") or []],
                "image_defaults": dict(notes.get("image_defaults") or {}),
                "change": str(notes.get("change") or ""),
                "video": bool(notes.get("video", False)),
                "beloved_only": bool(notes.get("beloved_only", False)),
                "bytes": file.stat().st_size,
            }
        )
    return found


def video_installed(folder: Path) -> list[dict[str, Any]]:
    """The subset of installed LoRAs allowed on /v1/videos/generations.

    The explicit server-side video LoRA allowlist: only add-ons whose notes
    declare ``video: true`` may be used for video generation. This is the
    contract that ``choose()`` enforces when ``is_video=True``.
    """
    return [lora for lora in installed(folder) if lora.get("video", False)]


def fits(lora: dict[str, Any], model: str) -> bool:
    """Whether it was made for this model. One that does not say is let through."""
    return not lora["models"] or any(part.lower() in (model or "").lower() for part in lora["models"])


def _asked(value: Any) -> list[tuple[str, Any]]:
    """The names and strengths in a request: a list, the same as JSON, or ``name:0.8, other``."""
    if value in (None, "", [], {}):
        return []
    if isinstance(value, str) and value.strip()[:1] in "[{":
        try:
            value = json.loads(value)
        except ValueError:
            raise ValueError("lora must be a list of names with strengths.") from None
    if isinstance(value, str):
        value = [part.strip() for part in value.split(",") if part.strip()]
    if isinstance(value, dict):
        value = [value]
    if not isinstance(value, list):
        raise ValueError("lora must be a list of names with strengths.")
    asked = []
    for one in value:
        if isinstance(one, dict):
            asked.append((str(one.get("name") or ""), one.get("strength")))
        else:
            name, _colon, strength = str(one).partition(":")
            asked.append((name.strip(), strength.strip() or None))
    return asked


def requested(value: Any) -> list[tuple[str, Any]]:
    """The (name, strength) pairs a request asks for, for engines that keep their own LoRA library."""
    return _asked(value)


def choose(value: Any, folder: Path, model: str, is_video: bool = False, is_beloved: bool = False) -> list[dict[str, Any]]:
    """The add-ons a request asks for, each with its ``strength``. ValueError says what is wrong with it."""
    there = {lora["name"]: lora for lora in installed(folder)}
    chosen: dict[str, dict[str, Any]] = {}
    for name, strength in _asked(value):
        name = name.removesuffix(".safetensors")
        lora = there.get(name)
        if lora is None:
            raise ValueError(f"There is no LoRA named {name!r}. Installed: {', '.join(there) or 'none'}.")
        if not fits(lora, model):
            raise ValueError(
                f"{lora['label']} was made for {' or '.join(lora['models'])} and does not work with {model}."
            )
        if is_video and not lora.get("video"):
            raise ValueError(f"{lora['label']} cannot be used for video generation.")
        if lora.get("beloved_only") and not is_beloved:
            raise ValueError(f"{lora['label']} is restricted to beloved requests.")
        try:
            strong = float(strength) if strength not in (None, "") else lora["strength"]
        except (TypeError, ValueError):
            raise ValueError(f"The strength of {name} must be a number.") from None
        if not -STRONGEST <= strong <= STRONGEST:
            raise ValueError(f"The strength of {name} must lie between {-STRONGEST} and {STRONGEST}.")
        chosen[name] = {**lora, "strength": strong}
    for name in [other for lora in chosen.values() if lora["strength"] for other in lora["with"]]:
        if name in there and fits(there[name], model):
            chosen.setdefault(name, there[name])
    if len(chosen) > MOST_AT_ONCE:
        raise ValueError(f"At most {MOST_AT_ONCE} LoRAs work together.")
    return list(chosen.values())


def for_the_engine(chosen: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The same in the words of stable-diffusion.cpp, which wants the full path as its container sees it."""
    return [{"path": f"{ENGINE_FOLDER}/{lora['name']}.safetensors", "multiplier": lora["strength"]} for lora in chosen]

def for_the_native_engine(loras: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Engine LoRAs re-keyed as names relative to the LoRA model directory.

    sd-server's native JSON lora field resolves paths against its cached entries
    (names relative to --lora-model-dir), not arbitrary absolute paths. The DGL
    script path still uses for_the_engine's absolute paths.
    """
    prefix = ENGINE_FOLDER.rstrip("/") + "/"
    out: list[dict[str, Any]] = []
    for lora in loras or []:
        path = str(lora.get("path") or "")
        if path.startswith(prefix):
            path = path[len(prefix):]
        out.append({**lora, "path": path})
    return out


def from_link(link: str, name: str = "") -> tuple[str, str]:
    """The address to download and the name to keep it under, from a link to a file on Hugging Face."""
    match = _LINK.fullmatch((link or "").strip())
    if match is None:
        raise ValueError("Give the link to a .safetensors file on huggingface.co.")
    repo, version, file = match.groups()
    name = (name or Path(file).stem).strip().replace(" ", "_").removesuffix(".safetensors")
    if not _NAME.fullmatch(name):
        raise ValueError("A name has letters, digits, dots, dashes and underscores only.")
    return f"https://huggingface.co/{repo}/resolve/{version}/{file}", name


def notes_from(body: dict[str, Any]) -> dict[str, Any]:
    """What a person says about a new LoRA, checked. ValueError says what is wrong with it."""
    notes: dict[str, Any] = {key: str(body[key]).strip()[:600] for key in ("label", "about", "words") if body.get(key)}
    models = body.get("models") or []
    if isinstance(models, str):
        models = models.split(",")
    if models:
        notes["models"] = [str(part).strip() for part in models if str(part).strip()]
    if body.get("strength") not in (None, ""):
        try:
            notes["strength"] = float(body["strength"])
        except (TypeError, ValueError):
            raise ValueError("The strength must be a number.") from None
    for key, kind in (("steps", int), ("cfg_scale", float)):
        if body.get(key) not in (None, ""):
            try:
                notes.setdefault("image_defaults", {})[key] = kind(body[key])
            except (TypeError, ValueError):
                raise ValueError(f"{key} must be a number.") from None
    return notes


def write_notes(file: Path, notes: dict[str, Any]) -> None:
    file.write_text(json.dumps(notes, indent=2, ensure_ascii=False) + "\n")


def looks_like_a_lora(start: bytes, size: int) -> bool:
    """Whether a downloaded file holds LoRA weights: the head of a safetensors file names every part."""
    length = int.from_bytes(start[:8], "little")
    if not 2 <= length <= min(size - 8, len(start) - 8):
        return False
    try:
        parts = json.loads(start[8 : 8 + length])
    except ValueError:
        return False
    return any(re.search(r"lora|lokr|loha", part, re.IGNORECASE) for part in parts if part != "__metadata__")

def is_valid_lora_file(file: Path) -> bool:
    """Whether *file* has a readable safetensors header describing LoRA tensors.

    Failed downloads (tiny pages/JSON/HTML error bodies) are skipped rather than
    listed or selected as add-ons. Only the header is read, never the weights.
    """
    try:
        size = file.stat().st_size
        if size < 10:
            return False
        with file.open("rb") as fh:
            head = fh.read(8)
            if len(head) != 8:
                return False
            length = int.from_bytes(head, "little")
            if length < 2 or length > min(size - 8, 16 * 1024 * 1024):
                return False
            header = fh.read(length)
    except OSError:
        return False
    if len(header) != length:
        return False
    return looks_like_a_lora(head + header, size)

