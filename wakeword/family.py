"""Import the household's own wake word recordings from a gateway tar.gz.

SharedLLM's gateway exports clips as ``jarvis-wake-voice`` archives:

    hey_jarvis/<person>/<timestamp>.wav       recorder positives
    positive_phone/<person>-<timestamp>.wav   kept phone turns that said "Hey Jarvis"
    negative_household/<person>-<timestamp>.wav

The split here is deliberately conservative. Every person keeps at least
``ceil(30%)`` of their takes for evaluation (and any person named with
``--eval-only`` gives *all* takes to evaluation), so recall on real children is
measured on clips the model never saw. Evaluation clips are written under a
separate ``eval/`` tree; nothing from that tree can be picked up by a training
glob that points at ``train/``.

Real clips are children's voices: the archive is unpacked only into the private
data dir (outside git by default), never into the repository, and the import
step never uploads anything.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tarfile
import urllib.error
import urllib.request
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from wakeword.config import ENV_FAMILY_TOKEN, assert_private_data_dir, family_dir

FORMAT = "jarvis-wake-voice"
EVAL_FRACTION_DEFAULT = 0.30
NEGATIVE_FOLDERS = ("negative_household",)
POSITIVE_FOLDERS = ("hey_jarvis", "positive_phone")


@dataclass(frozen=True)
class FamilyClip:
    person: str
    folder: str
    filename: str
    member: str
    sidecar: str | None


def _person_from(tar_name: str) -> FamilyClip | None:
    parts = [part for part in tar_name.split("/") if part]
    if len(parts) < 2:
        return None
    folder = parts[0]
    name = parts[-1]
    if not name.endswith(".wav"):
        return None
    if folder == "hey_jarvis" and len(parts) >= 3:
        person = parts[1]
    elif folder in ("positive_phone", *NEGATIVE_FOLDERS):
        person = name.split("-", 1)[0] if "-" in name else ""
    else:
        return None
    if not person:
        return None
    sidecar = f"{tar_name}.json"
    return FamilyClip(person=person, folder=folder, filename=name, member=tar_name, sidecar=sidecar)


def _safe_member(name: str) -> bool:
    path = Path(name)
    return bool(name) and not path.is_absolute() and ".." not in path.parts and not path.name.startswith(".")


def _hash_key(item: tuple[str, str]) -> str:
    person, name = item
    return hashlib.sha256(f"{person}/{name}".encode()).hexdigest()


def split_takes(
    clips: Iterable[tuple[str, str]],
    eval_fraction: float = EVAL_FRACTION_DEFAULT,
    eval_only: Iterable[str] = (),
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Split ``(person, filename)`` positives into (train, eval), per person.

    The order is a stable hash of the names, so the same archive always yields
    the same split. A person named in ``eval_only`` contributes nothing to
    training. Otherwise at least 30% (by default) of their takes, and at least
    one take when they have two or more, are held out.
    """
    fraction = float(eval_fraction)
    if not 0.0 <= fraction < 1.0:
        raise ValueError("eval_fraction must be within 0.0 <= x < 1.0")
    held = {person.strip().lower() for person in eval_only if person and person.strip()}
    grouped: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for person, name in clips:
        grouped[person].append((person, name))
    train: list[tuple[str, str]] = []
    evaluation: list[tuple[str, str]] = []
    for person in sorted(grouped):
        items = sorted(grouped[person], key=_hash_key)
        count = len(items)
        if person.lower() in held:
            eval_count = count
        elif fraction <= 0:
            eval_count = 0
        elif count == 1:
            eval_count = 1
        else:
            eval_count = max(1, math.ceil(count * fraction))
            eval_count = min(eval_count, count - 1)
        evaluation.extend(items[:eval_count])
        train.extend(items[eval_count:])
    return sorted(train), sorted(evaluation)


def _read_manifest(tar: tarfile.TarFile) -> dict[str, Any]:
    try:
        member = tar.getmember("manifest.json")
    except KeyError as exc:
        raise ValueError("the archive has no manifest.json") from exc
    handle = tar.extractfile(member)
    if handle is None:
        raise ValueError("the archive manifest.json is unreadable")
    try:
        doc = json.loads(handle.read().decode("utf-8"))
    except ValueError as exc:
        raise ValueError("the archive manifest.json is not valid JSON") from exc
    if not isinstance(doc, dict) or doc.get("format") != FORMAT:
        raise ValueError(f"not a {FORMAT} archive")
    return doc


def _urlopen_bytes(url: str, token: str | None, timeout: float = 120.0) -> bytes:
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    request = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read()
    except urllib.error.HTTPError as exc:  # pragma: no cover - live path
        raise RuntimeError(f"family export answered {exc.code}") from exc
    except urllib.error.URLError as exc:  # pragma: no cover - live path
        raise RuntimeError(f"family export is unreachable: {exc.reason}") from exc


def _write_clip(tar: tarfile.TarFile, member_name: str, target: Path) -> str:
    handle = tar.extractfile(member_name)
    if handle is None:
        raise ValueError(f"archive member {member_name} is unreadable")
    payload = handle.read()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def import_family_clips(
    source: str | Path,
    dest: str | Path,
    eval_fraction: float = EVAL_FRACTION_DEFAULT,
    eval_only: Iterable[str] = (),
    token: str | None = None,
    force: bool = False,
    log=print,
) -> dict[str, Any]:
    """Unpack, split and record the household archive. Returns the split report."""
    target_root = assert_private_data_dir(Path(dest))
    out = family_dir(target_root)
    report_path = out / "split.json"
    if report_path.is_file() and not force:
        existing = json.loads(report_path.read_text(encoding="utf-8"))
        existing["already_imported"] = True
        log(f"family clips already imported: {report_path}")
        return existing

    archive_path: Path
    if str(source).startswith(("http://", "https://")):
        secret = token or os.getenv(ENV_FAMILY_TOKEN)
        if not secret:
            raise ValueError(
                "a family export URL needs a bearer token; pass --token or set "
                f"{ENV_FAMILY_TOKEN} (never hard-code it)"
            )
        out.mkdir(parents=True, exist_ok=True)
        archive_path = out / "wake-voice.tar.gz"
        archive_path.write_bytes(_urlopen_bytes(str(source), secret))
    else:
        archive_path = Path(source).expanduser()
        if not archive_path.is_file():
            raise FileNotFoundError(f"no such family archive: {archive_path}")

    out.mkdir(parents=True, exist_ok=True)
    train_dir = out / "train"
    eval_dir = out / "eval"
    negatives_out = train_dir / "negatives"
    for folder in (train_dir / "positives", eval_dir / "positives", negatives_out):
        folder.mkdir(parents=True, exist_ok=True)

    with tarfile.open(archive_path, "r:gz") as tar:
        manifest = _read_manifest(tar)
        positives: list[FamilyClip] = []
        negatives: list[FamilyClip] = []
        members = tar.getmembers()
        member_names = {item.name for item in members}
        for member in members:
            if not member.isfile() or not _safe_member(member.name):
                continue
            clip = _person_from(member.name)
            if clip is None:
                continue
            (positives if clip.folder in POSITIVE_FOLDERS else negatives).append(clip)

        split_train, split_eval = split_takes(
            [(clip.person, clip.filename) for clip in positives],
            eval_fraction=eval_fraction,
            eval_only=eval_only,
        )
        train_keys = {(person, name) for person, name in split_train}
        eval_keys = {(person, name) for person, name in split_eval}

        assignments: list[dict[str, Any]] = []
        for clip in positives:
            key = (clip.person, clip.filename)
            if key in eval_keys:
                partition, target_dir = "eval", eval_dir / "positives" / clip.person
            elif key in train_keys:
                partition, target_dir = "train", train_dir / "positives" / clip.person
            else:  # pragma: no cover - split_takes covers every clip
                continue
            digest = _write_clip(tar, clip.member, target_dir / clip.filename)
            if clip.sidecar and clip.sidecar in member_names:
                _write_clip(tar, clip.sidecar, target_dir / f"{clip.filename}.json")
            assignments.append(
                {
                    "person": clip.person,
                    "file": clip.filename,
                    "split": partition,
                    "relative": str((target_dir / clip.filename).relative_to(out)),
                    "sha256": digest,
                }
            )
        for clip in negatives:
            target_dir = negatives_out / clip.person
            digest = _write_clip(tar, clip.member, target_dir / clip.filename)
            if clip.sidecar and clip.sidecar in member_names:
                _write_clip(tar, clip.sidecar, target_dir / f"{clip.filename}.json")
            assignments.append(
                {
                    "person": clip.person,
                    "file": clip.filename,
                    "split": "negative",
                    "relative": str((target_dir / clip.filename).relative_to(out)),
                    "sha256": digest,
                }
            )

    people: dict[str, dict[str, int]] = {}
    for item in assignments:
        bucket = people.setdefault(item["person"], {"train": 0, "eval": 0, "negative": 0})
        bucket[item["split"]] = bucket.get(item["split"], 0) + 1
    report = {
        "format": FORMAT,
        "version": 1,
        "privacy": "household only: never commit, upload or sync these clips",
        "archive_sha256": hashlib.sha256(archive_path.read_bytes()).hexdigest(),
        "archive_manifest": manifest,
        "eval_fraction": float(eval_fraction),
        "eval_only": sorted({person.strip().lower() for person in eval_only if person and person.strip()}),
        "people": people,
        "counts": {
            "train": len(split_train),
            "eval": len(split_eval),
            "negatives": len(negatives),
        },
        "assignments": assignments,
    }
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    log(
        f"imported family clips: {report['counts']['train']} train, "
        f"{report['counts']['eval']} eval, {report['counts']['negatives']} negatives -> {out}"
    )
    return report
